//! A large matrix on the GPU, and products with it.

use std::sync::Arc;

use cutile::prelude::*;
use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::GpuError;
use crate::device::{upload_vec, upload_vec_2d};
use crate::gemm::{INNER, TILE, multiply};

/// Rows per tensor.
pub(crate) const CHUNK: usize = 1 << 18;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    /// `z[c] = x[rows of part c]ᵀ y[rows of part c]`, parts being `BC * BK` rows. With few
    /// columns, the parts are what keeps many tiles busy at once; they also keep single
    /// precision sums short.
    #[cutile::entry()]
    fn multiply_transposed<const BM: i32, const BN: i32, const BK: i32, const BC: i32>(
        z: &mut Tensor<f32, { [1, BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        y: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let first: i32 = pid.0 * BC;
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for k in 0i32..BC {
            let tx: Tile<f32, { [BK, BM] }> = x.load_tile(shape![BK, BM], [first + k, pid.1]);
            let tx: Tile<f32, { [BM, BK] }> = tx.transpose();
            let ty: Tile<f32, { [BK, BN] }> = y.load_tile(shape![BK, BN], [first + k, pid.2]);
            acc = mma(tx, ty, acc);
        }
        z.store(acc.reshape(shape![1, BM, BN]));
    }
}

/// `xᵀ y`, summed in double precision over parts of the rows.
pub(crate) fn multiply_transposed(
    x: &Arc<Tensor<f32>>,
    y: &Arc<Tensor<f32>>,
    [n, d, l]: [usize; 3],
) -> Result<Array2<f64>, GpuError> {
    // Enough parts for some thousand tiles, as more only means more to copy. Three sizes,
    // because each is compiled on its own.
    let tiles = d.div_ceil(TILE[0]) * l.div_ceil(TILE[1]);
    let steps = [64, 512, 4096]
        .into_iter()
        .rev()
        .find(|s| n * tiles / (s * INNER) >= 2048)
        .unwrap_or(64);
    let parts = n.div_ceil(steps * INNER);
    let z = api::zeros::<f32>(&[parts, d, l]).partition([1, TILE[0], TILE[1]]);
    let generics = [TILE[0], TILE[1], INNER, steps].map(|n| n.to_string());
    let (z, ..) = kernels::multiply_transposed(z, x.clone(), y.clone())
        .generics(generics.to_vec())
        .sync()
        .map_err(GpuError::device)?;
    let host = z
        .unpartition()
        .to_host_vec()
        .sync()
        .map_err(GpuError::device)?;
    let mut out = Array2::zeros((d, l));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .for_each(|(i, mut row)| {
            for part in host.chunks_exact(d * l) {
                for (o, v) in row.iter_mut().zip(&part[i * l..(i + 1) * l]) {
                    *o += f64::from(*v);
                }
            }
        });
    Ok(out)
}

/// A matrix in single precision, in tensors of [`CHUNK`] rows.
#[derive(Default)]
pub(crate) struct Rows {
    pub chunks: Vec<(usize, Arc<Tensor<f32>>)>,
    pub dim: usize,
}

impl Rows {
    pub fn upload(x: ArrayView2<f64>) -> Result<Self, GpuError> {
        let chunks = x
            .axis_chunks_iter(Axis(0), CHUNK)
            .map(|part| Ok((part.nrows(), Arc::new(upload_f64(part)?))))
            .collect::<Result<_, GpuError>>()?;
        Ok(Self {
            chunks,
            dim: x.ncols(),
        })
    }

    /// The product with `z`, on the GPU.
    pub fn multiply(&self, z: ArrayView2<f64>) -> Result<Rows, GpuError> {
        let dim = z.ncols();
        let z = Arc::new(upload_f64(z)?);
        let chunks = self
            .chunks
            .iter()
            .map(|(n, x)| Ok((*n, Arc::new(multiply(x, &z, [*n, dim])?))))
            .collect::<Result<_, GpuError>>()?;
        Ok(Self { chunks, dim })
    }

    /// `selfᵀ y`.
    pub fn multiply_transposed(&self, y: &Rows) -> Result<Array2<f64>, GpuError> {
        let mut out = Array2::zeros((self.dim, y.dim));
        for ((n, x), (_, y_chunk)) in self.chunks.iter().zip(&y.chunks) {
            out += &multiply_transposed(x, y_chunk, [*n, self.dim, y.dim])?;
        }
        Ok(out)
    }
}

/// Uploads values rounded to single precision.
pub(crate) fn upload_f64(x: ArrayView2<f64>) -> Result<Tensor<f32>, GpuError> {
    let (n, d) = x.dim();
    let mut host = vec![0f32; n * d];
    host.par_chunks_mut(d)
        .zip(x.axis_iter(Axis(0)).into_par_iter())
        .for_each(|(to, from)| to.iter_mut().zip(from).for_each(|(t, f)| *t = *f as f32));
    if d == 0 || n == 0 {
        return upload_vec(host);
    }
    upload_vec_2d(host, [n, d])
}
