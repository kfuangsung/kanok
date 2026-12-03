//! Matrix multiplication in tiles.

use std::sync::Arc;

use cutile::prelude::*;
use ndarray::{Array2, ArrayView2};

use crate::GpuError;
use crate::device::upload;

/// Rows and columns of an output tile, and how much of the inner dimension is
/// read at once. The fastest of the sizes measured on an RTX 3060; larger tiles
/// run out of registers.
pub(crate) const TILE: [usize; 2] = [64, 128];
pub(crate) const INNER: usize = 16;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    /// `z = x y`. Parts of a tile outside `x` and `y` read as zero.
    #[cutile::entry()]
    fn multiply<const BM: i32, const BN: i32, const BK: i32>(
        z: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        y: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let inner: i32 = get_shape_dim(x.shape(), 1i32);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for k in 0i32..ceil_div(inner, BK) {
            let tx: Tile<f32, { [BM, BK] }> = x.load_tile(shape![BM, BK], [pid.0, k]);
            let ty: Tile<f32, { [BK, BN] }> = y.load_tile(shape![BK, BN], [k, pid.1]);
            acc = mma(tx, ty, acc);
        }
        z.store(acc);
    }
}

/// `x y`, staying on the GPU.
pub(crate) fn multiply(
    x: &Arc<Tensor<f32>>,
    y: &Arc<Tensor<f32>>,
    shape: [usize; 2],
) -> Result<Tensor<f32>, GpuError> {
    let z = api::zeros::<f32>(&shape).partition(TILE);
    let generics = [TILE[0], TILE[1], INNER].map(|n| n.to_string()).to_vec();
    let (z, _, _) = kernels::multiply(z, x.clone(), y.clone())
        .generics(generics)
        .sync()
        .map_err(GpuError::device)?;
    Ok(z.unpartition())
}

/// The matrix product `a b` on the GPU.
pub fn gemm(a: ArrayView2<f32>, b: ArrayView2<f32>) -> Result<Array2<f32>, GpuError> {
    if a.ncols() != b.nrows() {
        return Err(GpuError::InvalidInput(format!(
            "can't multiply {:?} by {:?}",
            a.dim(),
            b.dim()
        )));
    }
    let shape = [a.nrows(), b.ncols()];
    if a.ncols() == 0 || shape.contains(&0) {
        return Ok(Array2::zeros((shape[0], shape[1])));
    }
    let (x, y) = (Arc::new(upload(a)?), Arc::new(upload(b)?));
    let host = multiply(&x, &y, shape)?
        .to_host_vec()
        .sync()
        .map_err(GpuError::device)?;
    Ok(Array2::from_shape_vec((shape[0], shape[1]), host).expect("as many values as cells"))
}
