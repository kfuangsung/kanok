//! Exact nearest-neighbor search.
//!
//! The GPU multiplies queries and stored rows in tiles, as a GEMM would, but returns
//! only each query's best score in every block of rows. Let `t` be the
//! `k`-th largest of a query's block bests: `k` different rows score at least `t`, so
//! the true top `k` lies in blocks whose best is at least `t`. Those blocks, usually
//! `k` of them, are scored again on the CPU. Rounding on the GPU is covered by a
//! margin below `t`, so the answer is the CPU's, while only one number per block
//! crosses the bus.

use std::sync::Arc;

use cutile::prelude::*;
use kanok_core::Metric;
use kanok_core::retrieval::best_in;
use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use rayon::prelude::*;

use crate::GpuError;
use crate::device::{to_vec, upload, upload_vec};

/// Queries and rows per tile, and how much of the vectors is read at once (as in `gemm`).
const QUERIES: usize = 64;
const ROWS: usize = 128;
const INNER: usize = 16;
/// Rows per tensor on the GPU; a multiple of `ROWS`.
const CHUNK: usize = 1 << 18;
/// Queries sent to the GPU together.
const BATCH: usize = 4096;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    /// `best[i, j] = max over rows r of block j of (queries[i] · rows[r] + bias[r])`.
    #[cutile::entry()]
    fn block_best<const BM: i32, const BN: i32, const BK: i32, const BB: i32, const BS: i32>(
        best: &mut Tensor<f32, { [BM, BB] }>,
        queries: &Tensor<f32, { [-1, -1] }>,
        rows: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let inner: i32 = get_shape_dim(queries.shape(), 1i32);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for k in 0i32..ceil_div(inner, BK) {
            let q: Tile<f32, { [BM, BK] }> = queries.load_tile(shape![BM, BK], [pid.0, k]);
            let r: Tile<f32, { [BN, BK] }> = rows.load_tile(shape![BN, BK], [pid.1, k]);
            let r: Tile<f32, { [BK, BN] }> = r.transpose();
            acc = mma(q, r, acc);
        }
        let b: Tile<f32, { [BN] }> = bias.load_tile(shape![BN], [pid.1]);
        let b: Tile<f32, { [BM, BN] }> = b.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        // BN rows are BB blocks of BS rows.
        let blocks: Tile<f32, { [BM, BB, BS] }> = (acc + b).reshape(shape![BM, BB, BS]);
        let top: Tile<f32, { [BM, BB] }> = reduce_max(blocks, 2i32);
        best.store(top);
    }
}

/// Rows on the GPU, with the term added to their dot products.
struct Chunk {
    first: usize,
    rows: usize,
    values: Arc<Tensor<f32>>,
    bias: Arc<Tensor<f32>>,
}

/// Exact search over stored vectors; the GPU finds where the best ones are.
///
/// Values must be finite. Results are those of an exact search on the CPU, ties going
/// to the lower row.
pub struct FlatIndex {
    metric: Metric,
    /// Unit vectors under the cosine metric.
    data: Array2<f32>,
    /// Largest length of a stored vector.
    longest: f64,
    chunks: Vec<Chunk>,
}

impl FlatIndex {
    pub fn new(dim: usize, metric: Metric) -> Result<Self, GpuError> {
        if dim == 0 {
            return Err(GpuError::InvalidInput("dim must be > 0".into()));
        }
        Ok(Self {
            metric,
            data: Array2::zeros((0, dim)),
            longest: 0.,
            chunks: Vec::new(),
        })
    }

    pub fn dim(&self) -> usize {
        self.data.ncols()
    }

    pub fn len(&self) -> usize {
        self.data.nrows()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Appends rows; their ids continue from [`Self::len`]. On an error (such as too
    /// little GPU memory) the index is unchanged.
    pub fn add(&mut self, rows: ArrayView2<f32>) -> Result<(), GpuError> {
        let rows = self.prepare(rows)?;
        let old = self.len();
        let longest = rows_of(rows.view())
            .map(norm)
            .reduce(|| 0., f64::max)
            .max(self.longest);
        let mut data = std::mem::take(&mut self.data);
        if old == 0 {
            data = rows;
        } else {
            data.append(Axis(0), rows.view()).expect("same width");
        }

        // A part-filled last chunk is replaced by a larger one.
        let kept = self.chunks.len() - usize::from(!old.is_multiple_of(CHUNK));
        let uploaded: Result<Vec<Chunk>, GpuError> = (kept * CHUNK..data.nrows())
            .step_by(CHUNK)
            .map(|first| {
                let part = data.slice(s![first..(first + CHUNK).min(data.nrows()), ..]);
                self.upload_chunk(first, part)
            })
            .collect();
        match uploaded {
            Ok(new) => {
                self.chunks.truncate(kept);
                self.chunks.extend(new);
                self.longest = longest;
                self.data = data;
                Ok(())
            }
            Err(e) => {
                self.data = data.slice(s![..old, ..]).to_owned();
                Err(e)
            }
        }
    }

    fn upload_chunk(&self, first: usize, part: ArrayView2<f32>) -> Result<Chunk, GpuError> {
        let bias = match self.metric {
            Metric::Cosine => Array1::zeros(part.nrows()),
            Metric::Euclidean => rows_of(part)
                .map(|r| (-0.5 * norm(r).powi(2)) as f32)
                .collect::<Vec<_>>()
                .into(),
        };
        Ok(Chunk {
            first,
            rows: part.nrows(),
            values: Arc::new(upload(part)?),
            bias: Arc::new(upload_vec(bias.to_vec())?),
        })
    }

    /// Checked rows in row-major order, of unit length under the cosine metric.
    fn prepare(&self, rows: ArrayView2<f32>) -> Result<Array2<f32>, GpuError> {
        if rows.ncols() != self.dim() {
            return Err(GpuError::InvalidInput(format!(
                "expected vectors of length {}, got {}",
                self.dim(),
                rows.ncols()
            )));
        }
        let mut rows = Array2::from_shape_vec(rows.dim(), to_vec(rows)).expect("same size");
        if !rows_of(rows.view()).all(|r| r.iter().all(|v| v.is_finite())) {
            return Err(GpuError::InvalidInput("values must be finite".into()));
        }
        if self.metric == Metric::Cosine {
            let dim = self.dim();
            let values = rows.as_slice_mut().expect("row-major");
            values.par_chunks_mut(dim).with_min_len(64).for_each(|row| {
                let length = norm(row);
                if length > 0. {
                    row.iter_mut()
                        .for_each(|v| *v = (f64::from(*v) / length) as f32);
                }
            });
        }
        Ok(rows)
    }

    /// The `k` best rows for each query as `(id, score)`, best first. The score is the
    /// cosine similarity, or the distance under [`Metric::Euclidean`].
    pub fn search_batch(
        &self,
        queries: ArrayView2<f32>,
        k: usize,
    ) -> Result<Vec<Vec<(usize, f32)>>, GpuError> {
        let queries = self.prepare(queries)?;
        let k = k.min(self.len());
        if k == 0 {
            return Ok(vec![Vec::new(); queries.nrows()]);
        }
        let block = block_rows(self.len(), k, self.dim());
        let mut out = Vec::with_capacity(queries.nrows());
        for batch in queries.axis_chunks_iter(Axis(0), BATCH) {
            // Not enough blocks to leave any out.
            let full = self.chunks.iter().map(|c| c.rows / block).sum::<usize>();
            if full <= k {
                let all = std::iter::once(0..self.len());
                let all = |q: &[f32]| best_in(self.metric, self.data.view(), q, all.clone(), k);
                out.par_extend(rows_of(batch).map(all));
                continue;
            }
            let best = self
                .chunks
                .iter()
                .map(|c| self.block_best(batch, c, block))
                .collect::<Result<Vec<_>, _>>()?;
            out.par_extend(
                rows_of(batch)
                    .enumerate()
                    .map(|(i, q)| self.rescore(q, &best, i, k, block)),
            );
        }
        Ok(out)
    }

    /// Best score of every block of a chunk (columns) for each query (rows).
    fn block_best(
        &self,
        queries: ArrayView2<f32>,
        c: &Chunk,
        block: usize,
    ) -> Result<Array2<f32>, GpuError> {
        let shape = [queries.nrows(), c.rows.div_ceil(block)];
        let q = Arc::new(upload(queries)?);
        // One number per block, also for the empty blocks that fill up the last tile.
        let padded = [shape[0], c.rows.div_ceil(ROWS) * (ROWS / block)];
        let out = api::zeros::<f32>(&padded).partition([QUERIES, ROWS / block]);
        let generics = [QUERIES, ROWS, INNER, ROWS / block, block]
            .map(|n| n.to_string())
            .to_vec();
        let (out, ..) = kernels::block_best(out, q, c.values.clone(), c.bias.clone())
            .generics(generics)
            .sync()
            .map_err(GpuError::device)?;
        let host = out
            .unpartition()
            .to_host_vec()
            .sync()
            .map_err(GpuError::device)?;
        let mut best =
            Array2::from_shape_vec((padded[0], padded[1]), host).expect("as many values as cells");
        best.slice_collapse(s![.., ..shape[1]]);
        Ok(best)
    }

    /// The top `k` of query `i`, looking only into blocks that can hold it.
    fn rescore(
        &self,
        q: &[f32],
        best: &[Array2<f32>],
        i: usize,
        k: usize,
        block: usize,
    ) -> Vec<(usize, f32)> {
        let blocks = || {
            self.chunks.iter().zip(best).flat_map(move |(c, best)| {
                best.row(i).into_iter().enumerate().map(move |(b, v)| {
                    let rows = b * block..((b + 1) * block).min(c.rows);
                    (c.first + rows.start..c.first + rows.end, *v)
                })
            })
        };
        // The end of a part-filled block reads as zeros, which may look better than its
        // rows: such a block doesn't count towards the k-th best.
        let mut scores: Vec<f32> = blocks()
            .filter(|(rows, _)| rows.len() == block)
            .map(|(_, v)| v)
            .collect();
        scores.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
        let bound = f64::from(scores[k - 1]) - 2. * self.rounding(q);
        let ranges = blocks()
            .filter(|(_, v)| f64::from(*v) >= bound)
            .map(|(rows, _)| rows);
        best_in(self.metric, self.data.view(), q, ranges, k)
    }

    /// Bounds the rounding error of a score, on the GPU and on the CPU together: that of a
    /// dot product of `dim` terms plus the bias, with room to spare.
    fn rounding(&self, q: &[f32]) -> f64 {
        let terms = (self.dim() + 8) as f64 * f64::from(f32::EPSILON);
        let size = match self.metric {
            Metric::Cosine => 1.01,
            Metric::Euclidean => {
                let q = norm(q);
                (q + self.longest).powi(2)
            }
        };
        terms * size + f64::from(f32::MIN_POSITIVE)
    }
}

/// Rows per block. Fewer means less to score again (about `k` blocks of vectors per
/// query), more means less to copy back (a number per block). Within 13% of the fastest of
/// 4 to 128 for 70,000 to 1,000,000 rows of 50 to 784 values and `k` from 10 to 100.
fn block_rows(n: usize, k: usize, dim: usize) -> usize {
    let balance = 4. * (n as f64 / (k * dim) as f64).sqrt();
    1 << (balance.log2().round().clamp(4., 7.) as u32)
}

fn rows_of<'a>(x: ArrayView2<'a, f32>) -> impl IndexedParallelIterator<Item = &'a [f32]> {
    let d = x.ncols();
    x.to_slice().expect("row-major").par_chunks(d)
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt()
}
