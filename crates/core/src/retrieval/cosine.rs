//! Exact (brute-force) top-k cosine similarity search.
//!
//! Every stored vector is L2-normalized once on insert, so cosine similarity
//! at query time is a plain dot product: `cos(q, x) = q̂ · x̂`.

use ndarray::{ArrayView1, ArrayView2, Axis, s};
use rayon::prelude::*;

use super::topk::TopK;
use super::vector::{dot, normalize};
use crate::KanokError;

/// Most stored rows scored by one rayon task.
const MAX_BLOCK_ROWS: usize = 1024;
/// Fewest stored rows worth a rayon task of their own.
const MIN_BLOCK_ROWS: usize = 128;
/// Queries scored together against a block; bounds the score buffer
/// (`QUERY_TILE × MAX_BLOCK_ROWS` floats = 1 MiB per task).
const QUERY_TILE: usize = 256;
/// Below this many queries in a tile, a GEMM's packing costs more than it
/// saves: score with one dot product per (query, row) instead.
const GEMM_MIN_QUERIES: usize = 8;

/// A flat index of unit-length vectors searched exhaustively.
#[derive(Debug, Clone)]
pub struct CosineIndex {
    dim: usize,
    /// Row-major `len × dim` matrix of normalized vectors.
    data: Vec<f32>,
}

impl CosineIndex {
    /// An empty index for vectors of length `dim`.
    pub fn new(dim: usize) -> Result<Self, KanokError> {
        if dim == 0 {
            return Err(KanokError::InvalidParameter("dim must be > 0".into()));
        }
        Ok(Self {
            dim,
            data: Vec::new(),
        })
    }

    /// An index holding the rows of `embeddings`.
    pub fn from_array(embeddings: ArrayView2<f32>) -> Result<Self, KanokError> {
        let mut index = Self::new(embeddings.ncols())?;
        index.add(embeddings)?;
        Ok(index)
    }

    /// Appends the rows of `embeddings`; their ids continue from [`Self::len`].
    pub fn add(&mut self, embeddings: ArrayView2<f32>) -> Result<(), KanokError> {
        check_dim(self.dim, embeddings.ncols())?;
        self.data.reserve(embeddings.len());
        for row in embeddings.rows() {
            let start = self.data.len();
            self.data.extend(row.iter());
            normalize(&mut self.data[start..]);
        }
        Ok(())
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The `k` most similar vectors as `(id, cosine similarity)`, best first.
    pub fn search(
        &self,
        query: ArrayView1<f32>,
        k: usize,
    ) -> Result<Vec<(usize, f32)>, KanokError> {
        let mut hits = self.search_batch(query.insert_axis(Axis(0)), k)?;
        Ok(hits.pop().unwrap_or_default())
    }

    /// [`Self::search`] for each row of `queries`.
    ///
    /// Scores are computed as matrix products of a tile of queries against a
    /// block of stored rows (`matrixmultiply` GEMM, which picks AVX/FMA at
    /// runtime), so each block is read from memory once per query tile rather
    /// than once per query. Blocks are spread over threads with rayon, each
    /// keeps a top-k per query, and the per-block winners are merged.
    pub fn search_batch(
        &self,
        queries: ArrayView2<f32>,
        k: usize,
    ) -> Result<Vec<Vec<(usize, f32)>>, KanokError> {
        check_dim(self.dim, queries.ncols())?;
        let (n, k) = (self.len(), k.min(self.len()));
        let mut queries = queries.to_owned();
        for mut q in queries.rows_mut() {
            normalize(q.as_slice_mut().expect("owned array is contiguous"));
        }
        let data = ArrayView2::from_shape((n, self.dim), &self.data).expect("len * dim floats");

        // Enough blocks to keep every thread busy, but not so small that
        // per-task overhead dominates.
        let block_rows = n
            .div_ceil(rayon::current_num_threads() * 4)
            .clamp(MIN_BLOCK_ROWS, MAX_BLOCK_ROWS);

        let mut out = Vec::with_capacity(queries.nrows());
        for tile in queries.axis_chunks_iter(Axis(0), QUERY_TILE) {
            let empty = || -> Vec<TopK<f32>> { (0..tile.nrows()).map(|_| TopK::new(k)).collect() };
            let best = (0..n.div_ceil(block_rows))
                .into_par_iter()
                .map(|block| {
                    let first = block * block_rows;
                    let rows = data.slice(s![first..(first + block_rows).min(n), ..]);
                    let mut tops = empty();
                    if tile.nrows() < GEMM_MIN_QUERIES {
                        for (top, q) in tops.iter_mut().zip(tile.rows()) {
                            let q = q.as_slice().expect("owned array is contiguous");
                            for (i, row) in rows.rows().into_iter().enumerate() {
                                let row = row.as_slice().expect("index rows are contiguous");
                                top.push(first + i, dot(q, row));
                            }
                        }
                    } else {
                        // (tile × dim) · (dim × rows) = one row of scores per query.
                        let scores = tile.dot(&rows.t());
                        for (top, row) in tops.iter_mut().zip(scores.rows()) {
                            for (i, &score) in row.iter().enumerate() {
                                top.push(first + i, score);
                            }
                        }
                    }
                    tops
                })
                .reduce(empty, |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(x, y)| x.merge(y));
                    a
                });
            out.extend(best.into_iter().map(TopK::into_sorted_vec));
        }
        Ok(out)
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
    use crate::retrieval::topk::top_k;
    use approx::assert_relative_eq;
    use ndarray::{Array2, array};

    /// Deterministic pseudo-random matrix with entries in [-1, 1).
    fn random_matrix(rows: usize, cols: usize, seed: u64) -> Array2<f32> {
        let mut state = seed;
        Array2::from_shape_simple_fn((rows, cols), || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2. - 1.
        })
    }

    fn naive_cosine(a: ArrayView1<f32>, b: ArrayView1<f32>) -> f32 {
        let (na, nb) = (a.dot(&a).sqrt(), b.dot(&b).sqrt());
        if na == 0. || nb == 0. {
            0.
        } else {
            a.dot(&b) / (na * nb)
        }
    }

    #[test]
    fn finds_exact_match_and_scores() {
        let data = array![[1., 0.], [0., 2.], [1., 1.], [-3., 0.]];
        let index = CosineIndex::from_array(data.view()).unwrap();
        let hits = index.search(array![2., 0.].view(), 4).unwrap();
        let ids: Vec<_> = hits.iter().map(|h| h.0).collect();
        assert_eq!(ids, vec![0, 2, 1, 3]);
        assert_relative_eq!(hits[0].1, 1.0);
        assert_relative_eq!(hits[1].1, std::f32::consts::FRAC_1_SQRT_2);
        assert_relative_eq!(hits[2].1, 0.0);
        assert_relative_eq!(hits[3].1, -1.0);
    }

    #[test]
    fn matches_naive_on_random_data() {
        // Enough rows for several parallel blocks.
        let data = random_matrix(3 * MAX_BLOCK_ROWS + 17, 24, 7);
        // More queries than GEMM_MIN_QUERIES, so both scoring paths run.
        let queries = random_matrix(GEMM_MIN_QUERIES + 2, 24, 99);
        let index = CosineIndex::from_array(data.view()).unwrap();
        let batch = index.search_batch(queries.view(), 10).unwrap();
        for (qi, q) in queries.rows().into_iter().enumerate() {
            let scores: Vec<f32> = data
                .rows()
                .into_iter()
                .map(|r| naive_cosine(q, r))
                .collect();
            let expected = top_k(&scores, 10);
            let single = index.search(q, 10).unwrap();
            for got in [&single, &batch[qi]] {
                let ids: Vec<_> = got.iter().map(|h| h.0).collect();
                let exp_ids: Vec<_> = expected.iter().map(|h| h.0).collect();
                assert_eq!(ids, exp_ids);
                for (g, e) in got.iter().zip(&expected) {
                    assert_relative_eq!(g.1, e.1, epsilon = 1e-5);
                }
            }
        }
    }

    #[test]
    fn add_continues_ids_and_k_is_capped() {
        let mut index = CosineIndex::new(2).unwrap();
        assert!(index.is_empty());
        assert!(index.search(array![1., 0.].view(), 3).unwrap().is_empty());
        index.add(array![[1., 0.]].view()).unwrap();
        index.add(array![[0., 1.], [1., 1.]].view()).unwrap();
        assert_eq!(index.len(), 3);
        let hits = index.search(array![0., 1.].view(), 10).unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].0, 1);
    }

    #[test]
    fn zero_vectors_score_zero() {
        let index = CosineIndex::from_array(array![[0., 0.], [1., 0.]].view()).unwrap();
        let hits = index.search(array![1., 0.].view(), 2).unwrap();
        assert_eq!(hits, vec![(1, 1.0), (0, 0.0)]);
    }

    #[test]
    fn rejects_wrong_dimension() {
        let mut index = CosineIndex::new(3).unwrap();
        let err = KanokError::DimensionMismatch {
            expected: 3,
            got: 2,
        };
        assert_eq!(index.add(array![[1., 2.]].view()), Err(err.clone()));
        assert_eq!(index.search(array![1., 2.].view(), 1), Err(err.clone()));
        assert_eq!(index.search_batch(array![[1., 2.]].view(), 1), Err(err));
        assert!(CosineIndex::new(0).is_err());
    }
}
