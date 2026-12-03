//! UMAP (uniform manifold approximation and projection), following umap-learn's
//! defaults and its classic layout (McInnes, Healy & Melville, 2018).
//!
//! 1. Find each row's nearest neighbors: exactly for small data, with
//!    [`Hnsw`] above [`EXACT_MAX`] rows.
//! 2. Turn distances into membership strengths in `[0, 1]`, with a bandwidth per
//!    row, and merge both directions into one weighted graph.
//! 3. Start from the graph's spectral embedding.
//! 4. Move the points by stochastic gradient descent, so that edges are short and
//!    everything else is apart.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use super::sparse::Sparse;
use super::tsne::unit_rows;
use crate::decomposition::{NComponents, Pca};
use crate::neighbors::{knn, knn_query, sq_dist};
use crate::retrieval::Hnsw;
use crate::rng::Rng;
use crate::validate::check_features;
use crate::{KanokError, Metric};

mod graph;
mod layout;
mod spectral;
#[cfg(test)]
mod tests;

use graph::{NeighborTable, curve, drop_weak, fuzzy_union, membership, smooth_distances};
use layout::Layout;
use spectral::spectral_layout;

/// Data with more rows than this gets its neighbors from an HNSW index. On 16
/// threads, exact search was faster up to about here (50 to 784 features).
const EXACT_MAX: usize = 10_000;
/// Rows up to which umap-learn runs more epochs.
const SMALL: usize = 10_000;

/// Where the map starts.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum UmapInit {
    /// Eigenvectors of the graph's Laplacian.
    #[default]
    Spectral,
    Pca,
    Random,
    /// The given `n × n_components` map (rescaled to `[0, 10]` per axis).
    Array(Array2<f64>),
}

/// UMAP parameters (a builder).
#[derive(Debug, Clone, PartialEq)]
pub struct Umap {
    n_neighbors: usize,
    n_components: usize,
    metric: Metric,
    n_epochs: Option<usize>,
    learning_rate: f64,
    init: UmapInit,
    min_dist: f64,
    spread: f64,
    negative_sample_rate: usize,
    random_state: u64,
    reproducible: bool,
    transform_seed: u64,
}

impl Default for Umap {
    fn default() -> Self {
        Self {
            n_neighbors: 15,
            n_components: 2,
            metric: Metric::Euclidean,
            n_epochs: None,
            learning_rate: 1.,
            init: UmapInit::Spectral,
            min_dist: 0.1,
            spread: 1.,
            negative_sample_rate: 5,
            random_state: 0,
            reproducible: true,
            transform_seed: 42,
        }
    }
}

/// A fitted map.
#[derive(Debug, Clone)]
pub struct UmapModel {
    /// `n × n_components`.
    pub embedding: Array2<f32>,
    /// The symmetric neighbor graph with weights in `(0, 1]`.
    pub graph: Sparse,
    /// Bandwidth of each row's neighborhood.
    pub sigmas: Vec<f64>,
    /// Distance from each row to its nearest neighbor.
    pub rhos: Vec<f64>,
    /// The map's similarity is `1 / (1 + a d^(2b))`.
    pub a: f64,
    pub b: f64,
    /// Neighbors per row, counting the row itself (fewer than asked for on tiny data).
    pub n_neighbors: usize,
    params: Umap,
    /// The fitted rows, scaled to unit length under the cosine metric.
    data: Array2<f64>,
    index: Option<Hnsw>,
}

impl Umap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Size of the neighborhoods, counting the row itself (default 15).
    pub fn n_neighbors(mut self, n: usize) -> Self {
        self.n_neighbors = n;
        self
    }

    /// Dimensions of the map (default 2).
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    pub fn metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }

    /// Passes over the graph; `None` (default): 500 up to 10,000 rows, else 200.
    pub fn n_epochs(mut self, n: Option<usize>) -> Self {
        self.n_epochs = n;
        self
    }

    /// Initial step size (default 1).
    pub fn learning_rate(mut self, rate: f64) -> Self {
        self.learning_rate = rate;
        self
    }

    pub fn init(mut self, init: UmapInit) -> Self {
        self.init = init;
        self
    }

    /// How close points may lie in the map (default 0.1).
    pub fn min_dist(mut self, d: f64) -> Self {
        self.min_dist = d;
        self
    }

    /// The scale of the map (default 1).
    pub fn spread(mut self, spread: f64) -> Self {
        self.spread = spread;
        self
    }

    /// Random pushes per pull (default 5).
    pub fn negative_sample_rate(mut self, n: usize) -> Self {
        self.negative_sample_rate = n;
        self
    }

    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    /// `true` (default): one thread moves the points, so the same seed gives the
    /// same map. `false`: all threads do, faster and not reproducible.
    pub fn reproducible(mut self, reproducible: bool) -> Self {
        self.reproducible = reproducible;
        self
    }

    /// Seed for [`UmapModel::transform`] (default 42).
    pub fn transform_seed(mut self, seed: u64) -> Self {
        self.transform_seed = seed;
        self
    }

    fn check(&self, x: ArrayView2<f64>) -> Result<(), KanokError> {
        let (n, d) = x.dim();
        if n < 3 || d == 0 {
            return Err(KanokError::InvalidInput(format!(
                "UMAP needs at least 3 samples and 1 feature, got shape {:?}",
                x.dim()
            )));
        }
        check_features(x, d)?;
        let invalid = |msg: String| Err(KanokError::InvalidParameter(msg));
        if self.n_neighbors < 2 {
            return invalid("n_neighbors must be >= 2".into());
        }
        if self.n_components == 0 {
            return invalid("n_components must be >= 1".into());
        }
        if !(self.learning_rate.is_finite() && self.learning_rate > 0.) {
            return invalid(format!(
                "learning_rate must be > 0, got {}",
                self.learning_rate
            ));
        }
        if !(self.spread.is_finite() && self.spread > 0.) {
            return invalid(format!("spread must be > 0, got {}", self.spread));
        }
        if !(0. ..=self.spread).contains(&self.min_dist) {
            return invalid(format!(
                "min_dist must be between 0 and spread ({}), got {}",
                self.spread, self.min_dist
            ));
        }
        if let UmapInit::Array(y) = &self.init {
            if y.dim() != (n, self.n_components) {
                return Err(KanokError::InvalidInput(format!(
                    "init has shape {:?}, expected ({n}, {})",
                    y.dim(),
                    self.n_components
                )));
            }
            check_features(y.view(), self.n_components)?;
        }
        Ok(())
    }

    /// Distance from a squared Euclidean distance (of unit vectors for cosine).
    fn distance(&self, sq: f64) -> f64 {
        match self.metric {
            Metric::Euclidean => sq.sqrt(),
            Metric::Cosine => sq / 2.,
        }
    }

    /// Maps the rows of `x`.
    pub fn fit(&self, x: ArrayView2<f64>) -> Result<UmapModel, KanokError> {
        self.fit_from(x, None)
    }

    /// [`Self::fit`] with the nearest neighbors found elsewhere: each row of `neighbors`
    /// lists at least `n_neighbors - 1` rows, in any order. The row itself may be among
    /// them and isn't used. Distances are computed here.
    pub fn fit_with_neighbors(
        &self,
        x: ArrayView2<f64>,
        neighbors: ArrayView2<u32>,
    ) -> Result<UmapModel, KanokError> {
        self.fit_from(x, Some(neighbors))
    }

    fn fit_from(
        &self,
        x: ArrayView2<f64>,
        neighbors: Option<ArrayView2<u32>>,
    ) -> Result<UmapModel, KanokError> {
        self.check(x)?;
        let n = x.nrows();
        let data = match self.metric {
            Metric::Euclidean => x.as_standard_layout().into_owned(),
            Metric::Cosine => unit_rows(x)?.as_standard_layout().into_owned(),
        };
        let n_neighbors = self.n_neighbors.min(n - 1).max(2);
        let mut rng = Rng::new(self.random_state);
        let k = n_neighbors - 1;
        let mut index = None;
        let found = match neighbors {
            Some(ids) => listed(ids, &data, k)?,
            None if n > EXACT_MAX => {
                let built = index.insert(build_index(&data, n_neighbors, rng.next_u64())?);
                approximate(built, data.view(), &data, k, true)?
            }
            None => {
                let nn = knn(data.view(), k);
                nn.indices.into_iter().zip(nn.sq_dists).collect()
            }
        };
        let nn = self.neighbors(&found, k);
        let (sigmas, rhos) = smooth_distances(&nn, true);
        let graph = fuzzy_union(&nn, &sigmas, &rhos);
        let (a, b) = curve(self.spread, self.min_dist);

        let default_epochs = if n <= SMALL { 500 } else { 200 };
        let n_epochs = self.n_epochs.unwrap_or(default_epochs);
        let used = drop_weak(
            &graph,
            if n_epochs > 10 {
                n_epochs
            } else {
                default_epochs
            },
        );
        let mut y = self.start(x, &used, &mut rng)?;
        Layout {
            graph: &used,
            a,
            b,
            learning_rate: self.learning_rate,
            negative_sample_rate: self.negative_sample_rate,
            n_epochs,
            parallel: !self.reproducible,
            seed: rng.next_u64(),
        }
        .fit(&mut y, self.n_components);
        Ok(UmapModel {
            embedding: finite_map(y, n, self.n_components)?,
            graph,
            sigmas,
            rhos,
            a,
            b,
            n_neighbors,
            params: self.clone(),
            data,
            index,
        })
    }

    /// Each row itself, then its `k` nearest other rows (`found`, with squared distances).
    fn neighbors(&self, found: &[(u32, f64)], k: usize) -> NeighborTable {
        let size = found.len() / k * (k + 1);
        let mut table = NeighborTable {
            k: k + 1,
            indices: Vec::with_capacity(size),
            dists: Vec::with_capacity(size),
        };
        for (i, row) in found.chunks(k).enumerate() {
            table.indices.push(i as u32);
            table.dists.push(0.);
            for &(j, sq) in row {
                table.indices.push(j);
                table.dists.push(self.distance(sq));
            }
        }
        table
    }

    /// The starting map, row-major, each axis scaled to `[0, 10]`.
    fn start(
        &self,
        x: ArrayView2<f64>,
        graph: &Sparse,
        rng: &mut Rng,
    ) -> Result<Vec<f32>, KanokError> {
        let (n, dim) = (x.nrows(), self.n_components);
        let noisy = |mut y: Array2<f64>, rng: &mut Rng| {
            let largest = y.iter().fold(0f64, |m, v| m.max(v.abs()));
            if largest > 0. {
                y *= 10. / largest;
            }
            y.mapv_inplace(|v| v + 1e-4 * rng.normal());
            y
        };
        let mut y = match &self.init {
            UmapInit::Spectral => {
                let y = spectral_layout(x, graph, dim, rng);
                noisy(y, rng)
            }
            UmapInit::Pca => {
                let pca = Pca::new(NComponents::Count(dim))
                    .random_state(rng.next_u64())
                    .fit(x)?;
                noisy(pca.transform(x)?, rng)
            }
            UmapInit::Random => {
                Array2::from_shape_simple_fn((n, dim), || 20. * rng.next_f64() - 10.)
            }
            UmapInit::Array(y) => y.clone(),
        };
        for mut axis in y.columns_mut() {
            let lo = axis.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = axis.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let scale = if hi > lo { 10. / (hi - lo) } else { 0. };
            axis.mapv_inplace(|v| (v - lo) * scale);
        }
        Ok(y.iter().map(|&v| v as f32).collect())
    }
}

impl UmapModel {
    pub fn n_features(&self) -> usize {
        self.data.ncols()
    }

    /// Places new rows on the fitted map, which stays as it is. The fitted data
    /// itself gives the fitted map.
    pub fn transform(&self, x: ArrayView2<f64>) -> Result<Array2<f32>, KanokError> {
        check_features(x, self.n_features())?;
        let (n, dim) = (x.nrows(), self.embedding.ncols());
        if n == 0 {
            return Ok(Array2::zeros((0, dim)));
        }
        let p = &self.params;
        let x = match p.metric {
            Metric::Euclidean => x.as_standard_layout().into_owned(),
            Metric::Cosine => unit_rows(x)?.as_standard_layout().into_owned(),
        };
        if x == self.data {
            return Ok(self.embedding.clone());
        }
        let k = self.n_neighbors;
        let found: Vec<(u32, f64)> = match &self.index {
            None => {
                let nn = knn_query(x.view(), self.data.view(), k);
                nn.indices.into_iter().zip(nn.sq_dists).collect()
            }
            Some(index) => approximate(index, x.view(), &self.data, k, false)?,
        };
        let nn = NeighborTable {
            k,
            indices: found.iter().map(|f| f.0).collect(),
            dists: found.iter().map(|f| p.distance(f.1)).collect(),
        };
        let (sigmas, rhos) = smooth_distances(&nn, false);
        let rows: Vec<Vec<(u32, f64)>> = nn
            .rows()
            .zip(sigmas.par_iter().zip(&rhos))
            .map(|((ids, dists), (&sigma, &rho))| {
                let mut row: Vec<(u32, f64)> = ids
                    .iter()
                    .zip(dists)
                    .map(|(&j, &d)| (j, membership(d, sigma, rho)))
                    .filter(|e| e.1 > 0.)
                    .collect();
                row.sort_unstable_by_key(|e| e.0);
                row
            })
            .collect();
        let graph = Sparse::from_rows(rows);
        // Start at the weighted mean of the neighbors, or on top of an identical row.
        let mut y = vec![0f32; n * dim];
        for (i, y) in y.chunks_mut(dim).enumerate() {
            if let Some((j, _)) = graph.row(i).find(|e| e.1 == 1.) {
                y.iter_mut()
                    .zip(self.embedding.row(j))
                    .for_each(|(y, e)| *y = *e);
                continue;
            }
            let total: f64 = graph.row(i).map(|e| e.1).sum();
            for (a, y) in y.iter_mut().enumerate() {
                let sum: f64 = graph
                    .row(i)
                    .map(|(j, w)| w * f64::from(self.embedding[[j, a]]))
                    .sum();
                *y = (sum / total) as f32;
            }
        }
        let n_epochs = match p.n_epochs {
            Some(e) => e / 3,
            None if n <= SMALL => 100,
            None => 30,
        };
        if n_epochs > 0 {
            let fixed: Vec<f32> = self.embedding.iter().copied().collect();
            Layout {
                graph: &drop_weak(&graph, n_epochs),
                a: self.a,
                b: self.b,
                learning_rate: p.learning_rate / 4.,
                negative_sample_rate: p.negative_sample_rate,
                n_epochs,
                parallel: !p.reproducible,
                seed: p.transform_seed,
            }
            .place(&mut y, &fixed, dim);
        }
        finite_map(y, n, dim)
    }
}

fn finite_map(y: Vec<f32>, n: usize, dim: usize) -> Result<Array2<f32>, KanokError> {
    if y.iter().all(|v| v.is_finite()) {
        Ok(Array2::from_shape_vec((n, dim), y).expect("n × dim values"))
    } else {
        Err(KanokError::Numerical(
            "the UMAP layout diverged; try a smaller learning_rate".into(),
        ))
    }
}

fn build_index(data: &Array2<f64>, n_neighbors: usize, seed: u64) -> Result<Hnsw, KanokError> {
    let mut index = Hnsw::builder()
        .metric(Metric::Euclidean)
        .ef_construction((4 * n_neighbors).max(100))
        .seed(seed)
        .build(data.ncols())?;
    index.add_parallel(data.mapv(|v| v as f32).view())?;
    Ok(index)
}

/// The `k` nearest of the rows listed for each row, with squared distances.
fn listed(
    ids: ArrayView2<u32>,
    data: &Array2<f64>,
    k: usize,
) -> Result<Vec<(u32, f64)>, KanokError> {
    let n = data.nrows();
    if ids.nrows() != n {
        return Err(KanokError::InvalidInput(format!(
            "neighbors has {} rows, expected {n}",
            ids.nrows()
        )));
    }
    if ids.iter().any(|&j| j as usize >= n) {
        return Err(KanokError::InvalidInput(format!(
            "neighbors must be row numbers below {n}"
        )));
    }
    let rows: Vec<Vec<(u32, f64)>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let q = data.row(i);
            let mut row: Vec<(u32, f64)> = ids
                .row(i)
                .iter()
                .filter(|&&j| j as usize != i)
                .map(|&j| (j, sq_dist(q, data.row(j as usize))))
                .collect();
            row.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            row.dedup();
            row.truncate(k);
            row
        })
        .collect();
    if let Some(i) = rows.iter().position(|r| r.len() < k) {
        return Err(KanokError::InvalidInput(format!(
            "row {i} needs {k} different neighbors, got {}",
            rows[i].len()
        )));
    }
    Ok(rows.into_iter().flatten().collect())
}

/// `k` neighbors per query from the index, with exact squared distances. With
/// `skip_self`, query `i` is row `i` of the data and not its own neighbor. Rows the
/// index can't find enough neighbors for are searched exactly.
fn approximate(
    index: &Hnsw,
    queries: ArrayView2<f64>,
    data: &Array2<f64>,
    k: usize,
    skip_self: bool,
) -> Result<Vec<(u32, f64)>, KanokError> {
    let wanted = k + usize::from(skip_self);
    let ef = (2 * wanted).max(60);
    let hits = index.search_batch(queries.mapv(|v| v as f32).view(), wanted, ef)?;
    let rows: Vec<Vec<(u32, f64)>> = hits
        .into_par_iter()
        .enumerate()
        .map(|(i, hits)| {
            let q = queries.row(i);
            let mut row: Vec<(u32, f64)> = hits
                .into_iter()
                .filter(|h| !(skip_self && h.0 == i))
                .map(|h| (h.0 as u32, sq_dist(q, data.row(h.0))))
                .collect();
            if row.len() < k {
                let one = queries.slice(ndarray::s![i..i + 1, ..]);
                let nn = knn_query(one, data.view(), wanted);
                row = nn
                    .indices
                    .into_iter()
                    .zip(nn.sq_dists)
                    .filter(|h| !(skip_self && h.0 as usize == i))
                    .collect();
            }
            row.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            row.truncate(k);
            row
        })
        .collect();
    Ok(rows.into_iter().flatten().collect())
}
