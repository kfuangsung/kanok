//! HNSW (Hierarchical Navigable Small World) approximate nearest-neighbor
//! search under cosine similarity or Euclidean distance.
//!
//! Follows Malkov & Yashunin (2016), "Efficient and robust approximate nearest
//! neighbor search using Hierarchical Navigable Small World graphs":
//! a stack of proximity graphs where each node appears on layer 0 and, with
//! exponentially decaying probability, on higher layers. A search descends
//! greedily from the sparse top layer, then does a best-first search with a
//! candidate list of size `ef` on layer 0.
//!
//! With [`Metric::Cosine`] (the default) vectors are L2-normalized on insert, and
//! the distance used internally is `-dot(q, x)`: smaller is closer, and the
//! reported score `dot(q, x)` is the cosine similarity, comparable with
//! [`super::CosineIndex`]. With [`Metric::Euclidean`] the squared distance is used
//! internally and the reported score is the distance.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

use super::vector::{dot, normalize, sq_l2};
use crate::{KanokError, Metric};

/// Highest layer a node can be assigned to (only reached with absurd luck).
const MAX_LEVEL: usize = 32;

/// Nodes inserted one by one before [`Hnsw::add_parallel`] starts batching.
const MIN_PARALLEL: usize = 256;
/// A batch is at most this fraction of the graph it searches...
const BATCH_FRACTION: usize = 16;
/// ...and at most this many rows.
const MAX_BATCH: usize = 4096;

/// Builder for [`Hnsw`].
#[derive(Debug, Clone)]
pub struct HnswBuilder {
    m: usize,
    ef_construction: usize,
    seed: u64,
    metric: Metric,
}

impl Default for HnswBuilder {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 200,
            seed: 42,
            metric: Metric::Cosine,
        }
    }
}

impl HnswBuilder {
    /// Links per node on layers ≥ 1 (layer 0 gets `2 * m`). Default 16.
    pub fn m(mut self, m: usize) -> Self {
        self.m = m;
        self
    }

    /// Candidate list size while inserting. Larger: better graph, slower build. Default 200.
    pub fn ef_construction(mut self, ef: usize) -> Self {
        self.ef_construction = ef;
        self
    }

    /// Seed for the layer assignment, so builds are reproducible. Default 42.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Default [`Metric::Cosine`].
    pub fn metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }

    pub fn build(self, dim: usize) -> Result<Hnsw, KanokError> {
        if dim == 0 {
            return Err(KanokError::InvalidParameter("dim must be > 0".into()));
        }
        if self.m < 2 {
            return Err(KanokError::InvalidParameter("m must be >= 2".into()));
        }
        if self.ef_construction == 0 {
            return Err(KanokError::InvalidParameter(
                "ef_construction must be > 0".into(),
            ));
        }
        Ok(Hnsw {
            dim,
            metric: self.metric,
            m: self.m,
            m0: 2 * self.m,
            ef_construction: self.ef_construction,
            level_mult: 1. / (self.m as f64).ln(),
            vectors: Vec::new(),
            links: Vec::new(),
            entry: None,
            max_level: 0,
            rng: SplitMix64(self.seed),
        })
    }
}

/// An HNSW index. Build with [`Hnsw::builder`].
#[derive(Debug, Clone)]
pub struct Hnsw {
    dim: usize,
    metric: Metric,
    m: usize,
    m0: usize,
    ef_construction: usize,
    /// `mL` in the paper: a node's level is `floor(-ln(U) * mL)`.
    level_mult: f64,
    /// Row-major; normalized under the cosine metric.
    vectors: Vec<f32>,
    /// `links[node][layer]` = neighbor ids of `node` on `layer`.
    links: Vec<Vec<Vec<u32>>>,
    entry: Option<u32>,
    max_level: usize,
    rng: SplitMix64,
}

impl Hnsw {
    pub fn builder() -> HnswBuilder {
        HnswBuilder::default()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn len(&self) -> usize {
        self.links.len()
    }

    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    /// Inserts the rows of `embeddings`; their ids continue from [`Self::len`].
    pub fn add(&mut self, embeddings: ArrayView2<f32>) -> Result<(), KanokError> {
        check_dim(self.dim, embeddings.ncols())?;
        if self.len() + embeddings.nrows() > u32::MAX as usize {
            return Err(KanokError::InvalidParameter(
                "index holds at most u32::MAX vectors".into(),
            ));
        }
        self.vectors.reserve(embeddings.len());
        self.links.reserve(embeddings.nrows());
        let mut visited = Visited::new(self.len() + embeddings.nrows());
        let mut v = vec![0f32; self.dim];
        for row in embeddings.rows() {
            v.iter_mut().zip(row.iter()).for_each(|(d, s)| *d = *s);
            self.prepare(&mut v);
            self.insert(&v, &mut visited);
        }
        Ok(())
    }

    /// [`Self::add`] on all cores: rows are inserted in batches, each batch searching
    /// the graph as it was before the batch.
    ///
    /// The graph doesn't depend on the number of threads, but it differs from the one
    /// `add` builds: rows of a batch don't link to each other. Batches stay small
    /// relative to the graph, so little recall is lost.
    pub fn add_parallel(&mut self, embeddings: ArrayView2<f32>) -> Result<(), KanokError> {
        check_dim(self.dim, embeddings.ncols())?;
        let (start, n) = (self.len(), embeddings.nrows());
        if start + n > u32::MAX as usize {
            return Err(KanokError::InvalidParameter(
                "index holds at most u32::MAX vectors".into(),
            ));
        }
        let mut new = embeddings.as_standard_layout().into_owned();
        new.axis_iter_mut(ndarray::Axis(0))
            .into_par_iter()
            .for_each(|mut v| self.prepare(v.as_slice_mut().expect("standard layout")));
        let row = |i: usize| new.row(i).to_slice().expect("standard layout");
        self.vectors.reserve(new.len());
        self.links.reserve(n);
        let mut visited = Visited::new(start + n);
        let mut next = 0;
        let mut pending: Option<usize> = None;
        while next < n {
            if self.len() < MIN_PARALLEL {
                let level = pending.take().unwrap_or_else(|| self.random_level());
                self.insert_at(row(next), level, &mut visited);
                next += 1;
                continue;
            }
            let size = (self.len() / BATCH_FRACTION)
                .clamp(1, MAX_BATCH)
                .min(n - next);
            let mut levels = Vec::with_capacity(size);
            while levels.len() < size {
                let level = pending.take().unwrap_or_else(|| self.random_level());
                if level > self.max_level {
                    pending = Some(level);
                    break;
                }
                levels.push(level);
            }
            self.insert_batch(
                &(next..next + levels.len()).map(row).collect::<Vec<_>>(),
                &levels,
            );
            next += levels.len();
            // A new top layer changes the entry point, so its node goes in alone.
            if let Some(level) = pending.take() {
                self.insert_at(row(next), level, &mut visited);
                next += 1;
            }
        }
        Ok(())
    }

    /// Inserts nodes that live on existing layers only.
    fn insert_batch(&mut self, rows: &[&[f32]], levels: &[usize]) {
        let Some(entry) = self.entry else {
            unreachable!("a batch follows sequential inserts")
        };
        let first = self.len() as u32;
        // Links of each new node, one list per layer.
        let new_links: Vec<Vec<Vec<u32>>> = rows
            .par_iter()
            .zip(levels)
            .map_init(
                || Visited::new(self.len()),
                |visited, (v, &level)| {
                    let mut eps = vec![self.cand(v, entry)];
                    for layer in (level + 1..=self.max_level).rev() {
                        eps = self.search_layer(v, &eps, 1, layer, visited);
                    }
                    let mut lists = vec![Vec::new(); level + 1];
                    for layer in (0..=level).rev() {
                        let found =
                            self.search_layer(v, &eps, self.ef_construction, layer, visited);
                        lists[layer] = self.select_neighbors(&found, self.m);
                        eps = found;
                    }
                    lists
                },
            )
            .collect();

        let mut back: Vec<(u32, u32, u32)> = Vec::new(); // (layer, node, new neighbor)
        for (i, lists) in new_links.iter().enumerate() {
            for (layer, list) in lists.iter().enumerate() {
                back.extend(list.iter().map(|&nb| (layer as u32, nb, first + i as u32)));
            }
        }
        back.par_sort_unstable();
        for v in rows {
            self.vectors.extend_from_slice(v);
        }
        self.links.extend(new_links);

        let groups: Vec<&[(u32, u32, u32)]> =
            back.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)).collect();
        let lists: Vec<Vec<u32>> = groups
            .par_iter()
            .map(|group| {
                let (layer, node) = (group[0].0 as usize, group[0].1);
                let mut list = self.links[node as usize][layer].clone();
                list.extend(group.iter().map(|g| g.2));
                let cap = self.max_links(layer);
                if list.len() > cap {
                    self.pruned(node, &list, cap)
                } else {
                    list
                }
            })
            .collect();
        for (group, list) in groups.iter().zip(lists) {
            self.links[group[0].1 as usize][group[0].0 as usize] = list;
        }
    }

    /// The approximate `k` nearest vectors as `(id, score)`, best first. The score is
    /// the cosine similarity, or the distance under [`Metric::Euclidean`]. `ef` (raised to at least `k`) trades speed for recall.
    pub fn search(
        &self,
        query: ArrayView1<f32>,
        k: usize,
        ef: usize,
    ) -> Result<Vec<(usize, f32)>, KanokError> {
        check_dim(self.dim, query.len())?;
        let mut visited = Visited::new(self.len());
        Ok(self.search_one(query, k, ef, &mut visited))
    }

    /// [`Self::search`] for each row of `queries`, in parallel.
    pub fn search_batch(
        &self,
        queries: ArrayView2<f32>,
        k: usize,
        ef: usize,
    ) -> Result<Vec<Vec<(usize, f32)>>, KanokError> {
        check_dim(self.dim, queries.ncols())?;
        let rows: Vec<ArrayView1<f32>> = queries.rows().into_iter().collect();
        Ok(rows
            .into_par_iter()
            .map_init(
                || Visited::new(self.len()),
                |visited, q| self.search_one(q, k, ef, visited),
            )
            .collect())
    }

    fn search_one(
        &self,
        query: ArrayView1<f32>,
        k: usize,
        ef: usize,
        visited: &mut Visited,
    ) -> Vec<(usize, f32)> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        if k == 0 {
            return Vec::new();
        }
        let mut q = query.to_vec();
        self.prepare(&mut q);

        let mut eps = vec![self.cand(&q, entry)];
        for layer in (1..=self.max_level).rev() {
            eps = self.search_layer(&q, &eps, 1, layer, visited);
        }
        self.search_layer(&q, &eps, ef.max(k), 0, visited)
            .into_iter()
            .take(k)
            .map(|c| (c.id as usize, self.score(c.dist)))
            .collect()
    }

    /// Inserts one normalized vector (Algorithm 1 in the paper).
    fn insert(&mut self, v: &[f32], visited: &mut Visited) {
        let level = self.random_level();
        self.insert_at(v, level, visited);
    }

    fn insert_at(&mut self, v: &[f32], level: usize, visited: &mut Visited) {
        let id = self.len() as u32;
        self.vectors.extend_from_slice(v);
        self.links.push(vec![Vec::new(); level + 1]);

        let Some(entry) = self.entry else {
            self.entry = Some(id);
            self.max_level = level;
            return;
        };

        // Greedy descent through the layers above the new node's level.
        let mut eps = vec![self.cand(v, entry)];
        for layer in (level + 1..=self.max_level).rev() {
            eps = self.search_layer(v, &eps, 1, layer, visited);
        }

        // Connect on every layer the new node lives on.
        for layer in (0..=level.min(self.max_level)).rev() {
            let found = self.search_layer(v, &eps, self.ef_construction, layer, visited);
            let neighbors = self.select_neighbors(&found, self.m);
            let cap = self.max_links(layer);
            for &nb in &neighbors {
                self.links[nb as usize][layer].push(id);
                if self.links[nb as usize][layer].len() > cap {
                    self.prune(nb, layer, cap);
                }
            }
            self.links[id as usize][layer] = neighbors;
            eps = found;
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry = Some(id);
        }
    }

    /// Best-first search on one layer (Algorithm 2). Returns up to `ef`
    /// nodes, closest first.
    fn search_layer(
        &self,
        q: &[f32],
        entry_points: &[Cand],
        ef: usize,
        layer: usize,
        visited: &mut Visited,
    ) -> Vec<Cand> {
        visited.reset(self.len());
        // `candidates` pops the closest unexplored node; `found` pops the
        // farthest of the current best `ef`.
        let mut candidates = BinaryHeap::with_capacity(ef * 2);
        let mut found = BinaryHeap::with_capacity(ef + 1);
        for &ep in entry_points {
            if visited.insert(ep.id) {
                candidates.push(Reverse(ep));
                found.push(ep);
            }
        }
        while found.len() > ef {
            found.pop();
        }

        while let Some(Reverse(c)) = candidates.pop() {
            let farthest = found.peek().map_or(f32::INFINITY, |f: &Cand| f.dist);
            if c.dist > farthest {
                break; // every remaining candidate is farther than all results
            }
            for &nb in &self.links[c.id as usize][layer] {
                if !visited.insert(nb) {
                    continue;
                }
                let cand = self.cand(q, nb);
                if found.len() < ef || cand.dist < found.peek().map_or(f32::INFINITY, |f| f.dist) {
                    candidates.push(Reverse(cand));
                    found.push(cand);
                    if found.len() > ef {
                        found.pop();
                    }
                }
            }
        }
        found.into_sorted_vec()
    }

    /// Neighbor-selection heuristic (Algorithm 4, keeping pruned links to
    /// fill up to `m`). `candidates` must be sorted closest first.
    ///
    /// A candidate is kept only if it is closer to the base node than to every
    /// neighbor already kept. This spreads links in different directions
    /// instead of clustering them, which keeps the graph navigable.
    fn select_neighbors(&self, candidates: &[Cand], m: usize) -> Vec<u32> {
        if candidates.len() <= m {
            return candidates.iter().map(|c| c.id).collect();
        }
        let mut kept: Vec<u32> = Vec::with_capacity(m);
        let mut pruned: Vec<u32> = Vec::new();
        for c in candidates {
            if kept.len() >= m {
                break;
            }
            let diverse = kept
                .iter()
                .all(|&s| self.dist(self.vector(c.id), self.vector(s)) > c.dist);
            if diverse {
                kept.push(c.id);
            } else {
                pruned.push(c.id);
            }
        }
        let missing = m - kept.len();
        kept.extend(pruned.into_iter().take(missing));
        kept
    }

    /// Shrinks `node`'s links on `layer` back to `cap`.
    fn prune(&mut self, node: u32, layer: usize, cap: usize) {
        self.links[node as usize][layer] =
            self.pruned(node, &self.links[node as usize][layer], cap);
    }

    /// The best `cap` of `list` as links of `node`.
    fn pruned(&self, node: u32, list: &[u32], cap: usize) -> Vec<u32> {
        let base = self.vector(node);
        let mut cands: Vec<Cand> = list
            .iter()
            .map(|&id| Cand {
                dist: self.dist(base, self.vector(id)),
                id,
            })
            .collect();
        cands.sort_unstable();
        self.select_neighbors(&cands, cap)
    }

    fn max_links(&self, layer: usize) -> usize {
        if layer == 0 { self.m0 } else { self.m }
    }

    fn random_level(&mut self) -> usize {
        let u = self.rng.next_unit();
        ((-u.ln() * self.level_mult) as usize).min(MAX_LEVEL)
    }

    fn prepare(&self, v: &mut [f32]) {
        if self.metric == Metric::Cosine {
            normalize(v);
        }
    }

    /// Smaller is closer.
    #[inline]
    fn dist(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric {
            Metric::Cosine => -dot(a, b),
            Metric::Euclidean => sq_l2(a, b),
        }
    }

    /// What the user sees for an internal distance.
    fn score(&self, dist: f32) -> f32 {
        match self.metric {
            Metric::Cosine => -dist,
            Metric::Euclidean => dist.sqrt(),
        }
    }

    #[inline]
    fn vector(&self, id: u32) -> &[f32] {
        let start = id as usize * self.dim;
        &self.vectors[start..start + self.dim]
    }

    #[inline]
    fn cand(&self, q: &[f32], id: u32) -> Cand {
        Cand {
            dist: self.dist(q, self.vector(id)),
            id,
        }
    }
}

/// A node with its distance to the current query; ordered by distance, then id.
#[derive(Debug, Clone, Copy)]
struct Cand {
    dist: f32,
    id: u32,
}

impl PartialEq for Cand {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then(self.id.cmp(&other.id))
    }
}

/// Visited set that clears in O(1): a node is visited when its mark equals
/// the current epoch, and starting a new search just bumps the epoch.
struct Visited {
    marks: Vec<u32>,
    epoch: u32,
}

impl Visited {
    fn new(n: usize) -> Self {
        Self {
            marks: vec![0; n],
            epoch: 0,
        }
    }

    fn reset(&mut self, n: usize) {
        if self.marks.len() < n {
            self.marks.resize(n, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 1;
        }
    }

    /// Marks `id`; returns `true` if it was not visited yet.
    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let mark = &mut self.marks[id as usize];
        if *mark == self.epoch {
            false
        } else {
            *mark = self.epoch;
            true
        }
    }
}

/// SplitMix64: a tiny, well-mixed PRNG; plenty for picking node levels.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1], so `ln` is always finite.
    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }
}

fn check_dim(expected: usize, got: usize) -> Result<(), KanokError> {
    if expected == got {
        Ok(())
    } else {
        Err(KanokError::DimensionMismatch { expected, got })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::CosineIndex;
    use ndarray::{Array2, array};
    use std::collections::HashSet;

    fn random_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f32> {
        let mut rng = SplitMix64(seed);
        Array2::from_shape_simple_fn((rows, cols), || rng.next_unit() as f32 * 2. - 1.)
    }

    fn euclidean_recall(hnsw: &Hnsw, data: &Array2<f32>, q: &Array2<f32>, k: usize) -> f64 {
        let hits = hnsw.search_batch(q.view(), k, 100).unwrap();
        let found: usize = hits
            .iter()
            .zip(q.rows())
            .map(|(hits, q)| {
                let mut all: Vec<(f32, usize)> = data
                    .rows()
                    .into_iter()
                    .enumerate()
                    .map(|(i, x)| ((&x - &q).mapv(|d| d * d).sum().sqrt(), i))
                    .collect();
                all.sort_by(|a, b| a.0.total_cmp(&b.0));
                for h in hits {
                    let truth = all.iter().find(|a| a.1 == h.0).unwrap().0;
                    assert!((h.1 - truth).abs() < 1e-4);
                }
                assert!(hits.windows(2).all(|w| w[0].1 <= w[1].1));
                let best: HashSet<usize> = all[..k].iter().map(|a| a.1).collect();
                hits.iter().filter(|h| best.contains(&h.0)).count()
            })
            .sum();
        found as f64 / (k * q.nrows()) as f64
    }

    #[test]
    fn euclidean_metric() {
        // Different lengths: the cosine and Euclidean neighbors differ.
        let mut data = random_matrix(2000, 16, 11);
        for (i, mut row) in data.rows_mut().into_iter().enumerate() {
            row *= 1. + (i % 7) as f32;
        }
        let queries = random_matrix(50, 16, 12) * 3.;
        let mut hnsw = Hnsw::builder().metric(Metric::Euclidean).build(16).unwrap();
        hnsw.add(data.view()).unwrap();
        assert_eq!(hnsw.metric(), Metric::Euclidean);
        assert!(euclidean_recall(&hnsw, &data, &queries, 10) >= 0.95);
        let hit = hnsw.search(data.row(5), 1, 50).unwrap()[0];
        assert_eq!(hit, (5, 0.));
    }

    #[test]
    fn parallel_build_is_accurate_and_independent_of_threads() {
        let data = random_matrix(3000, 16, 13);
        let queries = random_matrix(50, 16, 14);
        let build = |threads, metric| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            let mut h = Hnsw::builder().metric(metric).build(16).unwrap();
            pool.build()
                .unwrap()
                .install(|| h.add_parallel(data.view()).unwrap());
            h
        };
        let one = build(1, Metric::Euclidean);
        assert_eq!(one.links, build(7, Metric::Euclidean).links);
        assert!(euclidean_recall(&one, &data, &queries, 10) >= 0.95);
        assert!(recall_at_k(&build(4, Metric::Cosine), &data, &queries, 10, 100) >= 0.95);
        // Every node is there, within its link limits, and linked to valid nodes.
        assert_eq!(one.len(), 3000);
        for lists in &one.links {
            for (layer, list) in lists.iter().enumerate() {
                assert!(list.len() <= one.max_links(layer));
                assert!(list.iter().all(|&nb| one.links[nb as usize].len() > layer));
            }
        }
        // Adding in several calls works too, including to an empty or small index.
        let mut parts = Hnsw::builder().metric(Metric::Euclidean).build(16).unwrap();
        for part in [0..10, 10..700, 700..3000] {
            parts
                .add_parallel(data.slice(ndarray::s![part, ..]))
                .unwrap();
        }
        assert!(euclidean_recall(&parts, &data, &queries, 10) >= 0.95);
        assert!(parts.add_parallel(Array2::zeros((1, 3)).view()).is_err());
    }

    fn recall_at_k(
        hnsw: &Hnsw,
        data: &Array2<f32>,
        queries: &Array2<f32>,
        k: usize,
        ef: usize,
    ) -> f64 {
        let exact = CosineIndex::from_array(data.view())
            .unwrap()
            .search_batch(queries.view(), k)
            .unwrap();
        let approx = hnsw.search_batch(queries.view(), k, ef).unwrap();
        let hits: usize = exact
            .iter()
            .zip(&approx)
            .map(|(e, a)| {
                let truth: HashSet<_> = e.iter().map(|h| h.0).collect();
                a.iter().filter(|h| truth.contains(&h.0)).count()
            })
            .sum();
        hits as f64 / (k * queries.nrows()) as f64
    }

    #[test]
    fn high_recall_on_random_data() {
        let data = random_matrix(2000, 32, 1);
        let queries = random_matrix(100, 32, 2);
        let mut hnsw = Hnsw::builder().build(32).unwrap();
        hnsw.add(data.view()).unwrap();
        assert_eq!(hnsw.len(), 2000);
        let recall = recall_at_k(&hnsw, &data, &queries, 10, 100);
        assert!(recall >= 0.95, "recall@10 = {recall}");
    }

    #[test]
    fn finds_itself_and_reports_cosine() {
        let data = random_matrix(500, 16, 3);
        let mut hnsw = Hnsw::builder().m(8).build(16).unwrap();
        hnsw.add(data.view()).unwrap();
        for i in [0, 123, 499] {
            let hits = hnsw.search(data.row(i), 3, 32).unwrap();
            assert_eq!(hits[0].0, i);
            assert!((hits[0].1 - 1.).abs() < 1e-5);
            assert!(hits.windows(2).all(|w| w[0].1 >= w[1].1));
        }
    }

    #[test]
    fn incremental_add_and_small_cases() {
        let mut hnsw = Hnsw::builder().build(2).unwrap();
        assert!(
            hnsw.search(array![1., 0.].view(), 5, 10)
                .unwrap()
                .is_empty()
        );
        hnsw.add(array![[1., 0.]].view()).unwrap();
        hnsw.add(array![[0., 1.], [1., 1.]].view()).unwrap();
        let hits = hnsw.search(array![0., 1.].view(), 10, 10).unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].0, 1);
        assert!(
            hnsw.search(array![0., 1.].view(), 0, 10)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn same_seed_same_graph() {
        let data = random_matrix(300, 8, 4);
        let build = |seed| {
            let mut h = Hnsw::builder().seed(seed).build(8).unwrap();
            h.add(data.view()).unwrap();
            h
        };
        assert_eq!(build(7).links, build(7).links);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(Hnsw::builder().build(0).is_err());
        assert!(Hnsw::builder().m(1).build(4).is_err());
        assert!(Hnsw::builder().ef_construction(0).build(4).is_err());
        let mut hnsw = Hnsw::builder().build(3).unwrap();
        let err = Err(KanokError::DimensionMismatch {
            expected: 3,
            got: 2,
        });
        assert_eq!(hnsw.add(array![[1., 2.]].view()), err);
        assert_eq!(hnsw.search(array![1., 2.].view(), 1, 1).map(|_| ()), err);
    }
}
