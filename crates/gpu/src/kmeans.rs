//! K-means: distances for k-means++, and nearest centers.
//!
//! The nearest center `c` of `x` minimizes `|c|²/2 − x·c`. The GPU finds the smallest and
//! the second smallest of these. Where they are closer than single-precision rounding can
//! tell apart, it answers -1 and the CPU decides, so labels are those of the CPU.

use std::sync::Arc;

use cutile::prelude::*;
use kanok_core::cluster::{Device, KMeans, KMeansModel};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis, s};
use rayon::prelude::*;

use crate::GpuError;
use crate::device::upload_vec;
use crate::gemm::INNER;
use crate::rows::{CHUNK, Rows, upload_f64};

/// Rows and centers per tile.
const ROWS: usize = 64;
const CENTERS: usize = 128;
/// Points per tile while seeding.
const POINTS: usize = 16;
/// Values of rows and centers are up to about this far from the mean.
const LIMIT: f64 = 1e15;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    /// `sums[b, p]` = the sum over the rows of block `b` of `w * min(closest, dist)`, with
    /// `dist` the squared distance to `points[p]`.
    #[cutile::entry()]
    fn potentials<const BM: i32, const BP: i32, const BK: i32>(
        sums: &mut Tensor<f32, { [1, BP] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        x_sq: &Tensor<f32, { [-1] }>,
        w: &Tensor<f32, { [-1] }>,
        closest: &Tensor<f32, { [-1] }>,
        points: &Tensor<f32, { [-1, -1] }>,
        points_sq: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let dim: i32 = get_shape_dim(x.shape(), 1i32);
        let mut acc: Tile<f32, { [BM, BP] }> = constant(0.0f32, shape![BM, BP]);
        for k in 0i32..ceil_div(dim, BK) {
            let tx: Tile<f32, { [BM, BK] }> = x.load_tile(shape![BM, BK], [pid.0, k]);
            let tp: Tile<f32, { [BP, BK] }> = points.load_tile(shape![BP, BK], [pid.1, k]);
            let tp: Tile<f32, { [BK, BP] }> = tp.transpose();
            acc = mma(tx, tp, acc);
        }
        let xs: Tile<f32, { [BM] }> = x_sq.load_tile(shape![BM], [pid.0]);
        let xs: Tile<f32, { [BM, BP] }> = xs.reshape(shape![BM, 1]).broadcast(shape![BM, BP]);
        let ps: Tile<f32, { [BP] }> = points_sq.load_tile(shape![BP], [pid.1]);
        let ps: Tile<f32, { [BM, BP] }> = ps.reshape(shape![1, BP]).broadcast(shape![BM, BP]);
        let c: Tile<f32, { [BM] }> = closest.load_tile(shape![BM], [pid.0]);
        let c: Tile<f32, { [BM, BP] }> = c.reshape(shape![BM, 1]).broadcast(shape![BM, BP]);
        let tw: Tile<f32, { [BM] }> = w.load_tile(shape![BM], [pid.0]);
        let tw: Tile<f32, { [BM, BP] }> = tw.reshape(shape![BM, 1]).broadcast(shape![BM, BP]);
        let zero: Tile<f32, { [BM, BP] }> = constant(0.0f32, shape![BM, BP]);
        let dist: Tile<f32, { [BM, BP] }> = max_tile(xs + ps - acc - acc, zero);
        let total: Tile<f32, { [BP] }> = reduce_sum(min_tile(dist, c) * tw, 0i32);
        sums.store(total.reshape(shape![1, BP]));
    }

    /// `out = min(closest, dist)`, with `dist` the squared distance to `point`.
    #[cutile::entry()]
    fn closer<const BM: i32, const BK: i32>(
        out: &mut Tensor<f32, { [BM] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        x_sq: &Tensor<f32, { [-1] }>,
        closest: &Tensor<f32, { [-1] }>,
        point: &Tensor<f32, { [-1, -1] }>,
        point_sq: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let dim: i32 = get_shape_dim(x.shape(), 1i32);
        let mut acc: Tile<f32, { [BM, 1] }> = constant(0.0f32, shape![BM, 1]);
        for k in 0i32..ceil_div(dim, BK) {
            let tx: Tile<f32, { [BM, BK] }> = x.load_tile(shape![BM, BK], [pid.0, k]);
            let tp: Tile<f32, { [1, BK] }> = point.load_tile(shape![1, BK], [0i32, k]);
            let tp: Tile<f32, { [BK, 1] }> = tp.transpose();
            acc = mma(tx, tp, acc);
        }
        let dot: Tile<f32, { [BM] }> = acc.reshape(shape![BM]);
        let xs: Tile<f32, { [BM] }> = x_sq.load_tile(shape![BM], [pid.0]);
        let c: Tile<f32, { [BM] }> = closest.load_tile(shape![BM], [pid.0]);
        let zero: Tile<f32, { [BM] }> = constant(0.0f32, shape![BM]);
        let dist: Tile<f32, { [BM] }> = max_tile(
            xs + broadcast_scalar(point_sq, shape![BM]) - dot - dot,
            zero,
        );
        out.store(min_tile(c, dist));
    }

    /// `labels[i]` = the `j` with the smallest `bias[j] - x[i] · centers[j]`, or -1 if
    /// another one is within `x_norm[i] * slope + offset`.
    #[cutile::entry()]
    fn nearest<const BM: i32, const BN: i32, const BK: i32>(
        labels: &mut Tensor<i32, { [BM] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        x_norm: &Tensor<f32, { [-1] }>,
        centers: &Tensor<f32, { [-1, -1] }>,
        bias: &Tensor<f32, { [-1] }>,
        slope: f32,
        offset: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let dim: i32 = get_shape_dim(x.shape(), 1i32);
        let count: i32 = get_shape_dim(bias.shape(), 0i32);
        let huge: Tile<f32, { [BM] }> = constant(1.0e38f32, shape![BM]);
        let huge2: Tile<f32, { [BM, BN] }> = constant(1.0e38f32, shape![BM, BN]);
        let none: Tile<i32, { [BM, BN] }> = constant(2147483647i32, shape![BM, BN]);
        let column: Tile<i32, { [BN] }> = iota(shape![BN]);
        let column: Tile<i32, { [BM, BN] }> =
            column.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
        let mut best: Tile<f32, { [BM] }> = huge;
        let mut second: Tile<f32, { [BM] }> = huge;
        let mut label: Tile<i32, { [BM] }> = constant(0i32, shape![BM]);
        for j in 0i32..ceil_div(count, BN) {
            let b: Tile<f32, { [BN] }> = bias.load_tile(shape![BN], [j]);
            let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
            for k in 0i32..ceil_div(dim, BK) {
                let tx: Tile<f32, { [BM, BK] }> = x.load_tile(shape![BM, BK], [pid.0, k]);
                let tc: Tile<f32, { [BN, BK] }> = centers.load_tile(shape![BN, BK], [j, k]);
                let tc: Tile<f32, { [BK, BN] }> = tc.transpose();
                acc = mma(tx, tc, acc);
            }
            let b: Tile<f32, { [BM, BN] }> = b.reshape(shape![1, BN]).broadcast(shape![BM, BN]);
            let v: Tile<f32, { [BM, BN] }> = b - acc;
            // The smallest in this tile, its first column, and the smallest of the others.
            let low: Tile<f32, { [BM] }> = reduce_min(v, 1i32);
            let low2: Tile<f32, { [BM, BN] }> =
                low.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
            let at: Tile<i32, { [BM] }> = reduce_min(select(eq_tile(v, low2), column, none), 1i32);
            let at2: Tile<i32, { [BM, BN] }> = at.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
            let next: Tile<f32, { [BM] }> =
                reduce_min(select(eq_tile(column, at2), huge2, v), 1i32);
            // Combined with the tiles before.
            let better: Tile<bool, { [BM] }> = lt_tile(low, best);
            let base: Tile<i32, { [BM] }> = broadcast_scalar(j * BN, shape![BM]);
            label = select(better, at + base, label);
            second = select(better, min_tile(best, next), min_tile(second, low));
            best = min_tile(best, low);
        }
        let norm: Tile<f32, { [BM] }> = x_norm.load_tile(shape![BM], [pid.0]);
        let margin: Tile<f32, { [BM] }> =
            norm * broadcast_scalar(slope, shape![BM]) + broadcast_scalar(offset, shape![BM]);
        let unsure: Tile<bool, { [BM] }> = le_tile(second - best, margin);
        let ask: Tile<i32, { [BM] }> = constant(-1i32, shape![BM]);
        labels.store(select(unsure, ask, label));
    }
}

#[derive(Default)]
struct Distances {
    rows: Rows,
    /// Lengths of the rows, per chunk.
    norms: Vec<Arc<Tensor<f32>>>,
    /// Their squares, the weights, and the squared distances to the nearest seed.
    squares: Vec<Arc<Tensor<f32>>>,
    weights: Vec<Arc<Tensor<f32>>>,
    closest: Vec<Arc<Tensor<f32>>>,
}

/// A vector on the GPU, in the same pieces as [`Rows`].
fn upload_chunks(values: &[f64]) -> Result<Vec<Arc<Tensor<f32>>>, GpuError> {
    values
        .chunks(CHUNK)
        .map(|part| upload_vec(part.iter().map(|v| *v as f32).collect()).map(Arc::new))
        .collect()
}

impl Device for Distances {
    type Error = GpuError;

    fn load(&mut self, x: ArrayView2<f64>, w: ArrayView1<f64>) -> Result<(), GpuError> {
        let norms = norms(x);
        check_size(&norms)?;
        self.rows = Rows::upload(x)?;
        self.squares = upload_chunks(&norms.iter().map(|v| v * v).collect::<Vec<_>>())?;
        self.norms = upload_chunks(&norms)?;
        self.weights = upload_chunks(&w.to_vec())?;
        Ok(())
    }

    fn clear(&mut self) -> Result<(), GpuError> {
        let counts = self.rows.chunks.iter().map(|c| c.0);
        self.closest = counts
            .map(|n| upload_vec(vec![1e38; n]).map(Arc::new))
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    fn potentials(&mut self, points: ArrayView2<f64>) -> Result<Vec<f64>, GpuError> {
        let (m, d) = points.dim();
        let padded = m.next_multiple_of(POINTS);
        let mut full = Array2::zeros((padded, d));
        full.slice_mut(s![..m, ..]).assign(&points);
        let squares = full.rows().into_iter().map(|p| p.dot(&p) as f32).collect();
        let (full, squares) = (
            Arc::new(upload_f64(full.view())?),
            Arc::new(upload_vec(squares)?),
        );
        let generics = [ROWS, POINTS, INNER].map(|n| n.to_string());
        let mut out = vec![0.; m];
        for (c, (n, x)) in self.rows.chunks.iter().enumerate() {
            let sums = api::zeros::<f32>(&[n.div_ceil(ROWS), padded]).partition([1, POINTS]);
            let (sums, ..) = kernels::potentials(
                sums,
                x.clone(),
                self.squares[c].clone(),
                self.weights[c].clone(),
                self.closest[c].clone(),
                full.clone(),
                squares.clone(),
            )
            .generics(generics.to_vec())
            .sync()
            .map_err(GpuError::device)?;
            let host = sums
                .unpartition()
                .to_host_vec()
                .sync()
                .map_err(GpuError::device)?;
            for block in host.chunks_exact(padded) {
                for (o, v) in out.iter_mut().zip(block) {
                    *o += f64::from(*v);
                }
            }
        }
        Ok(out)
    }

    fn add(&mut self, point: ArrayView1<f64>, closest: &mut [f64]) -> Result<(), GpuError> {
        let square = point.dot(&point) as f32;
        let point = Arc::new(upload_f64(point.insert_axis(Axis(0)))?);
        let generics = [ROWS, INNER].map(|n| n.to_string());
        for (c, (n, x)) in self.rows.chunks.iter().enumerate() {
            let out = api::zeros::<f32>(&[*n]).partition([ROWS]);
            let (out, ..) = kernels::closer(
                out,
                x.clone(),
                self.squares[c].clone(),
                self.closest[c].clone(),
                point.clone(),
                square,
            )
            .generics(generics.to_vec())
            .sync()
            .map_err(GpuError::device)?;
            let out = Arc::new(out.unpartition());
            let host = out.clone().to_host_vec().sync().map_err(GpuError::device)?;
            for (to, from) in closest[c * CHUNK..].iter_mut().zip(&host) {
                *to = f64::from(*from);
            }
            self.closest[c] = out;
        }
        Ok(())
    }

    fn nearest(&mut self, centers: ArrayView2<f64>, labels: &mut [i32]) -> Result<(), GpuError> {
        let (k, d) = centers.dim();
        let lengths = norms(centers);
        check_size(&lengths)?;
        // The empty part of the last tile must never win.
        let padded = k.next_multiple_of(CENTERS);
        let mut bias = vec![1e38f32; padded];
        for (b, c) in bias.iter_mut().zip(&lengths) {
            *b = (0.5 * c * c) as f32;
        }
        let bias = Arc::new(upload_vec(bias)?);
        let mut full = Array2::zeros((padded, d));
        full.slice_mut(s![..k, ..]).assign(&centers);
        let full = Arc::new(upload_f64(full.view())?);
        // Twice the rounding error of a value: that of the inputs, of a dot product of `d`
        // terms, of the bias and of the difference.
        let longest = lengths.iter().copied().fold(0., f64::max);
        let eps = (d + 8) as f64 * f64::from(f32::EPSILON) * 1.01;
        let slope = (eps * longest) as f32;
        let tiny = (d + 8) as f64 * f64::from(f32::MIN_POSITIVE) * 1e2;
        let offset = (eps * longest * longest + tiny) as f32;
        let generics = [ROWS, CENTERS, INNER].map(|n| n.to_string());
        let mut first = 0;
        for ((n, x), norm) in self.rows.chunks.iter().zip(&self.norms) {
            let out = api::zeros::<i32>(&[*n]).partition([ROWS]);
            let (out, ..) = kernels::nearest(
                out,
                x.clone(),
                norm.clone(),
                full.clone(),
                bias.clone(),
                slope,
                offset,
            )
            .generics(generics.to_vec())
            .sync()
            .map_err(GpuError::device)?;
            let host = out
                .unpartition()
                .to_host_vec()
                .sync()
                .map_err(GpuError::device)?;
            labels[first..first + n].copy_from_slice(&host);
            first += n;
        }
        Ok(())
    }
}

fn norms(x: ArrayView2<f64>) -> Vec<f64> {
    x.axis_iter(Axis(0))
        .into_par_iter()
        .map(|r| r.dot(&r).sqrt())
        .collect()
}

fn check_size(norms: &[f64]) -> Result<(), GpuError> {
    if norms.iter().all(|v| *v <= LIMIT) {
        return Ok(());
    }
    Err(GpuError::InvalidInput(
        "values are too large for single precision; scale the data".into(),
    ))
}

/// Fits `model` with distances computed on the GPU. The same as on the CPU from the same
/// starting centers; k-means++ may pick others, as its distances are rounded.
pub fn kmeans(
    model: &KMeans,
    x: ArrayView2<f64>,
    sample_weight: Option<ArrayView1<f64>>,
) -> Result<KMeansModel, GpuError> {
    model.fit_on(x, sample_weight, &mut Distances::default())
}
