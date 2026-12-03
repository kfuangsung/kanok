//! K-means clustering, the same algorithm as scikit-learn's `KMeans`
//! (`algorithm="lloyd"`).
//!
//! K-means looks for `k` centers that minimize the *inertia*: the sum of
//! (weighted) squared distances from each point to its nearest center. Lloyd's
//! algorithm alternates two steps until the assignments stop changing:
//!
//! 1. **Assign** every point to its nearest center.
//! 2. **Update** every center to the (weighted) mean of its points.
//!
//! Each step can only lower the inertia, so it converges, but only to a local
//! minimum that depends on the starting centers. k-means++ starts from centers
//! spread out in proportion to squared distance, which usually lands close to
//! a good solution; `n_init` restarts keep the best run.
//!
//! The details follow scikit-learn so that, from the same starting centers,
//! the result is the same: X is centered first (for precision), the tolerance
//! is relative to the data's variance, empty clusters are moved to the points
//! farthest from their centers, and the labels are recomputed once more after
//! a non-strict convergence.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rayon::prelude::*;

use crate::KanokError;
use crate::rng::Rng;
use crate::validate::{Real, center, check_features, check_sample_weight, squared_lengths};

mod offload;
pub use offload::Device;

/// How to choose the starting centers.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum KMeansInit {
    /// k-means++ (greedy, `2 + ⌊ln k⌋` candidates per center), scikit-learn's default.
    #[default]
    KMeansPlusPlus,
    /// `k` distinct rows drawn with probability proportional to their weight.
    Random,
    /// These centers (`k × d`).
    Given(Array2<f64>),
}

/// How many times to run from different starting centers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NInit {
    /// 1 for k-means++ and given centers, 10 for random (scikit-learn's `"auto"`).
    #[default]
    Auto,
    Count(usize),
}

/// K-means parameters (a builder).
#[derive(Debug, Clone, PartialEq)]
pub struct KMeans {
    n_clusters: usize,
    init: KMeansInit,
    n_init: NInit,
    max_iter: usize,
    tol: f64,
    random_state: u64,
}

impl Default for KMeans {
    fn default() -> Self {
        Self {
            n_clusters: 8,
            init: KMeansInit::default(),
            n_init: NInit::Auto,
            max_iter: 300,
            tol: 1e-4,
            random_state: 0,
        }
    }
}

/// A fitted k-means model.
#[derive(Debug, Clone, PartialEq)]
pub struct KMeansModel {
    /// `k × d` cluster centers.
    pub centers: Array2<f64>,
    /// Cluster of each training point.
    pub labels: Array1<usize>,
    /// Weighted sum of squared distances to the nearest center.
    pub inertia: f64,
    /// Lloyd iterations of the kept run.
    pub n_iter: usize,
}

/// Rows per parallel task (scikit-learn's chunk size).
const CHUNK: usize = 256;

impl KMeans {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            ..Self::default()
        }
    }

    pub fn init(mut self, init: KMeansInit) -> Self {
        self.init = init;
        self
    }

    pub fn n_init(mut self, n_init: NInit) -> Self {
        self.n_init = n_init;
        self
    }

    /// Most Lloyd iterations per run (default 300).
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Stop when the centers move less than this, relative to the data's
    /// mean feature variance (default 1e-4).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    pub fn fit(&self, x: ArrayView2<f64>) -> Result<KMeansModel, KanokError> {
        self.fit_weighted(x, None)
    }

    pub fn fit_weighted(
        &self,
        x: ArrayView2<f64>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<KMeansModel, KanokError> {
        self.run(x, sample_weight, &mut Cpu::default())
    }

    /// [`Self::fit_weighted`] with the distances computed by `device`.
    pub fn fit_on<D: Device>(
        &self,
        x: ArrayView2<f64>,
        sample_weight: Option<ArrayView1<f64>>,
        device: &mut D,
    ) -> Result<KMeansModel, D::Error> {
        self.run(x, sample_weight, &mut offload::Offload::new(device))
    }

    fn run<S: Steps>(
        &self,
        x: ArrayView2<f64>,
        sample_weight: Option<ArrayView1<f64>>,
        steps: &mut S,
    ) -> Result<KMeansModel, S::Error> {
        let (n, d) = x.dim();
        let k = self.n_clusters;
        check_x(x)?;
        if k == 0 || k > n {
            return Err(KanokError::InvalidParameter(format!(
                "n_clusters must be in 1..={n} (the number of samples), got {k}"
            ))
            .into());
        }
        if self.max_iter == 0 || !(self.tol >= 0. && self.tol.is_finite()) {
            return Err(
                KanokError::InvalidParameter("max_iter must be >= 1 and tol >= 0".into()).into(),
            );
        }
        let w = match sample_weight {
            Some(w) => {
                check_sample_weight(w, n)?;
                w.to_owned()
            }
            None => Array1::ones(n),
        };
        if self.init == KMeansInit::Random && w.iter().filter(|&&v| v > 0.).count() < k {
            return Err(KanokError::InvalidInput(
                "init=random needs at least n_clusters samples with positive weight".into(),
            )
            .into());
        }
        let n_init = match (self.n_init, &self.init) {
            (NInit::Count(0), _) => {
                return Err(KanokError::InvalidParameter("n_init must be >= 1".into()).into());
            }
            (NInit::Count(c), KMeansInit::Given(_)) if c > 1 => 1, // scikit-learn warns and uses 1
            (NInit::Count(c), _) => c,
            (NInit::Auto, KMeansInit::Random) => 10,
            (NInit::Auto, _) => 1,
        };

        // Center the data: smaller numbers, less cancellation in ‖x‖² − 2x·c.
        let (mean, xc) = center(x);
        let x_sq = squared_lengths(xc.view());
        // Relative to the mean variance of the features.
        let tol = x_sq.sum() / (n * d) as f64 * self.tol;
        let data = Data {
            x: xc.view(),
            x_sq: x_sq.view(),
            w: w.view(),
        };
        steps.load(data)?;

        let mut rng = Rng::new(self.random_state);
        let mut best: Option<Run> = None;
        for _ in 0..n_init {
            let init = match &self.init {
                KMeansInit::KMeansPlusPlus => kmeans_plusplus(data, k, &mut rng, steps)?,
                KMeansInit::Random => random_rows(xc.view(), w.view(), k, &mut rng),
                KMeansInit::Given(c) => {
                    if c.dim() != (k, d) {
                        return Err(KanokError::InvalidParameter(format!(
                            "init centers have shape {:?}, expected ({k}, {d})",
                            c.dim()
                        ))
                        .into());
                    }
                    check_x(c.view())?;
                    c - &mean
                }
            };
            let run = lloyd(data, init, self.max_iter, tol, steps)?;
            let better = match &best {
                None => true,
                Some((labels, inertia, ..)) => {
                    run.1 < *inertia && !same_clustering(&run.0, labels, k)
                }
            };
            if better {
                best = Some(run);
            }
        }
        let (labels, inertia, centers, n_iter) = best.expect("n_init >= 1");
        Ok(KMeansModel {
            centers: centers + &mean,
            labels,
            inertia,
            n_iter,
        })
    }
}

impl KMeansModel {
    pub fn n_features(&self) -> usize {
        self.centers.ncols()
    }

    /// The nearest center of each row of `x`.
    pub fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<usize>, KanokError> {
        check_features(x, self.n_features())?;
        let w = Array1::ones(x.nrows());
        let mut labels = Array1::zeros(x.nrows());
        assign(
            x,
            w.view(),
            self.centers.view(),
            labels.as_slice_mut().expect("owned"),
            false,
        );
        Ok(labels)
    }

    /// Euclidean distance from each row of `x` to each center, `n × k`.
    pub fn transform(&self, x: ArrayView2<f64>) -> Result<Array2<f64>, KanokError> {
        check_features(x, self.n_features())?;
        let mut out = Array2::zeros((x.nrows(), self.centers.nrows()));
        out.axis_chunks_iter_mut(Axis(0), CHUNK)
            .into_par_iter()
            .zip(x.axis_chunks_iter(Axis(0), CHUNK).into_par_iter())
            .for_each(|(mut out, x)| {
                for (mut o, xi) in out.rows_mut().into_iter().zip(x.rows()) {
                    for (o, c) in o.iter_mut().zip(self.centers.rows()) {
                        *o = sq_dist(xi, c).sqrt();
                    }
                }
            });
        Ok(out)
    }

    /// Minus the inertia of `x` (higher is better, as scikit-learn's `score`).
    pub fn score(
        &self,
        x: ArrayView2<f64>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<f64, KanokError> {
        let labels = self.predict(x)?;
        let w = match sample_weight {
            Some(w) => {
                check_sample_weight(w, x.nrows())?;
                w.to_owned()
            }
            None => Array1::ones(x.nrows()),
        };
        Ok(-inertia(x, w.view(), self.centers.view(), labels.view()))
    }
}

fn check_x<T: Real>(x: ArrayView2<T>) -> Result<(), KanokError> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(KanokError::InvalidInput(format!(
            "X must have samples and features, got shape {:?}",
            x.dim()
        )));
    }
    check_features(x, x.ncols())
}

fn sq_dist(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Weighted sum of squared distances to the assigned centers.
fn inertia(
    x: ArrayView2<f64>,
    w: ArrayView1<f64>,
    centers: ArrayView2<f64>,
    labels: ArrayView1<usize>,
) -> f64 {
    // Added up in row order, so the result doesn't depend on the number of threads.
    let parts: Vec<f64> = (0..x.nrows())
        .into_par_iter()
        .with_min_len(CHUNK)
        .map(|i| sq_dist(x.row(i), centers.row(labels[i])) * w[i])
        .collect();
    parts.iter().sum()
}

/// The centered rows, their squared lengths and their weights.
#[derive(Clone, Copy)]
struct Data<'a> {
    x: ArrayView2<'a, f64>,
    x_sq: ArrayView1<'a, f64>,
    w: ArrayView1<'a, f64>,
}

/// Weighted sum of the rows of each cluster, and its total weight.
type Sums = (Array2<f64>, Array1<f64>);

/// The steps that compute distances.
trait Steps {
    type Error: From<KanokError>;

    fn load(&mut self, data: Data) -> Result<(), Self::Error>;

    /// Starts seeding with this row as the first center.
    fn seed(&mut self, data: Data, row: usize) -> Result<(), Self::Error>;

    /// The sum of [`Self::closest`] times weight if each of these rows were added.
    fn candidates(&mut self, data: Data, rows: &[usize]) -> Result<Vec<f64>, Self::Error>;

    /// Adds `rows[which]`, with `rows` those of the last [`Self::candidates`].
    fn choose(&mut self, data: Data, rows: &[usize], which: usize) -> Result<(), Self::Error>;

    /// Squared distance of every row to the nearest center so far.
    fn closest(&self) -> &[f64];

    /// The nearest center of every row, and with `update` the sums.
    fn assign(
        &mut self,
        data: Data,
        centers: ArrayView2<f64>,
        labels: &mut [usize],
        update: bool,
    ) -> Result<Option<Sums>, Self::Error>;
}

#[derive(Default)]
struct Cpu {
    closest: Vec<f64>,
    /// Squared distances of the candidates (rows) to every row.
    dists: Array2<f64>,
}

impl Cpu {
    /// Squared distances from the given rows (one row of the result each) to every
    /// row, computed in parallel over chunks of samples and clipped at 0 like
    /// scikit-learn's euclidean_distances.
    fn sq_distances(data: Data, rows: &[usize]) -> Array2<f64> {
        let Data { x, x_sq, .. } = data;
        let picked = x.select(Axis(0), rows);
        let mut out = Array2::<f64>::zeros((x.nrows(), rows.len()));
        out.axis_chunks_iter_mut(Axis(0), CHUNK)
            .into_par_iter()
            .zip(x.axis_chunks_iter(Axis(0), CHUNK).into_par_iter())
            .zip(x_sq.axis_chunks_iter(Axis(0), CHUNK).into_par_iter())
            .for_each(|((mut out, xc), xs)| {
                out.assign(&xc.dot(&picked.t()));
                for (mut row, &s) in out.rows_mut().into_iter().zip(xs) {
                    for (v, &r) in row.iter_mut().zip(rows) {
                        *v = (s - 2. * *v + x_sq[r]).max(0.);
                    }
                }
            });
        out.reversed_axes()
    }
}

impl Steps for Cpu {
    type Error = KanokError;

    fn load(&mut self, _: Data) -> Result<(), KanokError> {
        Ok(())
    }

    fn seed(&mut self, data: Data, row: usize) -> Result<(), KanokError> {
        self.closest = Self::sq_distances(data, &[row]).row(0).to_vec();
        Ok(())
    }

    fn candidates(&mut self, data: Data, rows: &[usize]) -> Result<Vec<f64>, KanokError> {
        self.dists = Self::sq_distances(data, rows);
        Ok(self
            .dists
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .zip(&self.closest)
                    .zip(data.w)
                    .map(|((a, b), wi)| a.min(*b) * wi)
                    .sum()
            })
            .collect())
    }

    fn choose(&mut self, _: Data, _: &[usize], which: usize) -> Result<(), KanokError> {
        for (c, &d) in self.closest.iter_mut().zip(self.dists.row(which)) {
            *c = c.min(d);
        }
        Ok(())
    }

    fn closest(&self) -> &[f64] {
        &self.closest
    }

    fn assign(
        &mut self,
        data: Data,
        centers: ArrayView2<f64>,
        labels: &mut [usize],
        update: bool,
    ) -> Result<Option<Sums>, KanokError> {
        Ok(assign(data.x, data.w, centers, labels, update))
    }
}

/// Greedy k-means++ (scikit-learn's `_kmeans_plusplus`): the first center is a
/// random row (weighted); each next one is the best of `2 + ⌊ln k⌋` rows drawn
/// with probability ∝ weight × squared distance to the nearest center so far.
fn kmeans_plusplus<S: Steps>(
    data: Data,
    k: usize,
    rng: &mut Rng,
    steps: &mut S,
) -> Result<Array2<f64>, S::Error> {
    let Data { x, w, .. } = data;
    let n = x.nrows();
    let trials = 2 + (k as f64).ln() as usize;
    let mut centers = Array2::zeros((k, x.ncols()));
    let first = weighted_draw(w.as_slice().expect("owned"), w.sum(), rng);
    centers.row_mut(0).assign(&x.row(first));
    steps.seed(data, first)?;
    for c in 1..k {
        let cumulative: Vec<f64> = steps
            .closest()
            .iter()
            .zip(w)
            .scan(0., |acc, (d, wi)| {
                *acc += d * wi;
                Some(*acc)
            })
            .collect();
        let pot = cumulative[n - 1];
        let candidates: Vec<usize> = (0..trials)
            .map(|_| {
                let u = rng.next_f64() * pot;
                cumulative.partition_point(|&s| s < u).min(n - 1)
            })
            .collect();
        let pots = steps.candidates(data, &candidates)?;
        let t = (0..trials).fold(0, |best, t| if pots[t] < pots[best] { t } else { best });
        steps.choose(data, &candidates, t)?;
        centers.row_mut(c).assign(&x.row(candidates[t]));
    }
    Ok(centers)
}

/// A row index drawn with probability proportional to `weights`.
fn weighted_draw(weights: &[f64], total: f64, rng: &mut Rng) -> usize {
    let u = rng.next_f64() * total;
    let mut acc = 0.;
    for (i, &v) in weights.iter().enumerate() {
        acc += v;
        if u < acc {
            return i;
        }
    }
    weights.len() - 1
}

/// `k` distinct rows, each drawn with probability ∝ weight among those left
/// (the caller checks that at least `k` rows have positive weight).
fn random_rows(x: ArrayView2<f64>, w: ArrayView1<f64>, k: usize, rng: &mut Rng) -> Array2<f64> {
    let mut weights = w.to_vec();
    let mut centers = Array2::zeros((k, x.ncols()));
    for c in 0..k {
        let total: f64 = weights.iter().sum();
        let i = weighted_draw(&weights, total, rng);
        weights[i] = 0.;
        centers.row_mut(c).assign(&x.row(i));
    }
    centers
}

/// Labels, inertia, centers and iterations.
type Run = (Array1<usize>, f64, Array2<f64>, usize);

/// One Lloyd run from `centers`: `(labels, inertia, centers, n_iter)`.
fn lloyd<S: Steps>(
    data: Data,
    mut centers: Array2<f64>,
    max_iter: usize,
    tol: f64,
    steps: &mut S,
) -> Result<Run, S::Error> {
    let Data { x, w, .. } = data;
    let n = x.nrows();
    let mut labels = vec![0usize; n];
    let mut labels_old = vec![usize::MAX; n];
    let mut strict = false;
    let mut iterations = 0;
    for i in 0..max_iter {
        iterations = i + 1;
        let (sums, weights) = steps
            .assign(data, centers.view(), &mut labels, true)?
            .expect("update requested");
        let new_centers = update_centers(x, w, centers.view(), sums, weights, &labels);
        let shift: f64 = new_centers
            .rows()
            .into_iter()
            .zip(centers.rows())
            .map(|(a, b)| sq_dist(a, b))
            .sum();
        centers = new_centers;
        if labels == labels_old {
            strict = true;
            break;
        }
        if shift <= tol {
            break;
        }
        labels_old.copy_from_slice(&labels);
    }
    if !strict {
        // Make the labels match the final centers.
        steps.assign(data, centers.view(), &mut labels, false)?;
    }
    let labels = Array1::from(labels);
    let inertia = inertia(x, w, centers.view(), labels.view());
    Ok((labels, inertia, centers, iterations))
}

/// Assigns each row to its nearest center (`‖c‖² − 2x·c`, first minimum wins).
/// With `update`, also returns the weighted sum of the rows and the total
/// weight of each cluster, accumulated per chunk and added in chunk order.
fn assign(
    x: ArrayView2<f64>,
    w: ArrayView1<f64>,
    centers: ArrayView2<f64>,
    labels: &mut [usize],
    update: bool,
) -> Option<Sums> {
    let (k, d) = centers.dim();
    let c_sq: Array1<f64> = centers.rows().into_iter().map(|r| r.dot(&r)).collect();
    let ct = centers.t();
    let partial: Vec<Option<Sums>> = labels
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(chunk, labels)| {
            let start = chunk * CHUNK;
            let xc = x.slice(s![start..start + labels.len(), ..]);
            let dots = xc.dot(&ct); // rows × k
            for (label, row) in labels.iter_mut().zip(dots.rows()) {
                let mut best = (f64::INFINITY, 0);
                for (j, (&dot, &cs)) in row.iter().zip(&c_sq).enumerate() {
                    let dist = cs - 2. * dot;
                    if dist < best.0 {
                        best = (dist, j);
                    }
                }
                *label = best.1;
            }
            update.then(|| {
                let mut sums = Array2::zeros((k, d));
                let mut weights = Array1::zeros(k);
                for ((xi, &l), &wi) in xc
                    .rows()
                    .into_iter()
                    .zip(labels.iter())
                    .zip(w.slice(s![start..start + labels.len()]))
                {
                    sums.row_mut(l).scaled_add(wi, &xi);
                    weights[l] += wi;
                }
                (sums, weights)
            })
        })
        .collect();
    if !update {
        return None;
    }
    let mut sums = Array2::zeros((k, d));
    let mut weights = Array1::zeros(k);
    for (s, wt) in partial.into_iter().flatten() {
        sums += &s;
        weights += &wt;
    }
    Some((sums, weights))
}

/// New centers from the per-cluster sums, after moving empty clusters to the
/// points farthest from their current center (scikit-learn's rule).
fn update_centers(
    x: ArrayView2<f64>,
    w: ArrayView1<f64>,
    old: ArrayView2<f64>,
    mut sums: Array2<f64>,
    mut weights: Array1<f64>,
    labels: &[usize],
) -> Array2<f64> {
    let empty: Vec<usize> = (0..weights.len()).filter(|&j| weights[j] == 0.).collect();
    if !empty.is_empty() {
        let dist: Vec<f64> = x
            .rows()
            .into_iter()
            .zip(labels)
            .map(|(xi, &l)| sq_dist(xi, old.row(l)))
            .collect();
        if dist.iter().copied().fold(0., f64::max) > 0. {
            let mut far: Vec<usize> = (0..dist.len()).collect();
            far.sort_by(|&a, &b| dist[b].total_cmp(&dist[a]));
            for (&new_id, &far_idx) in empty.iter().zip(&far) {
                let wi = w[far_idx];
                let old_id = labels[far_idx];
                let xi = x.row(far_idx);
                sums.row_mut(old_id).scaled_add(-wi, &xi);
                sums.row_mut(new_id).assign(&(&xi * wi));
                weights[new_id] = wi;
                weights[old_id] -= wi;
            }
        }
    }
    // Clusters still empty sit on the heaviest cluster's center.
    let heaviest = weights
        .iter()
        .enumerate()
        .fold(
            (0, f64::NEG_INFINITY),
            |b, (j, &v)| if v > b.1 { (j, v) } else { b },
        )
        .0;
    for j in 0..weights.len() {
        if weights[j] > 0. {
            let alpha = 1. / weights[j];
            sums.row_mut(j).mapv_inplace(|v| v * alpha);
        }
    }
    for j in 0..weights.len() {
        if weights[j] <= 0. {
            let row = sums.row(heaviest).to_owned();
            sums.row_mut(j).assign(&row);
        }
    }
    sums
}

/// Whether two labelings are the same partition up to renaming clusters.
fn same_clustering(a: &Array1<usize>, b: &Array1<usize>, k: usize) -> bool {
    let mut mapping = vec![usize::MAX; k];
    for (&x, &y) in a.iter().zip(b) {
        if mapping[x] == usize::MAX {
            mapping[x] = y;
        } else if mapping[x] != y {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests;
