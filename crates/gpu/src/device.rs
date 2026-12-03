use std::sync::Arc;

use cutile::prelude::*;
use ndarray::{ArrayView2, Axis};
use rayon::prelude::*;

use crate::GpuError;

/// Whether a CUDA device can be used.
pub fn is_available() -> bool {
    api::zeros::<f32>(&[1]).sync().is_ok()
}

/// Copies a matrix to the GPU, row-major.
pub(crate) fn upload(x: ArrayView2<f32>) -> Result<Tensor<f32>, GpuError> {
    let (n, d) = x.dim();
    upload_vec_2d(to_vec(x), [n, d])
}

/// The values in row-major order, copied in parallel: a fresh allocation is mostly page
/// faults.
pub(crate) fn to_vec(x: ArrayView2<f32>) -> Vec<f32> {
    let mut out = vec![0.; x.len()];
    if x.is_empty() {
        return out;
    }
    out.par_chunks_mut(x.ncols())
        .zip(x.axis_iter(Axis(0)).into_par_iter())
        .with_min_len(64)
        .for_each(|(to, from)| match from.to_slice() {
            Some(from) => to.copy_from_slice(from),
            None => to.iter_mut().zip(from).for_each(|(t, f)| *t = *f),
        });
    out
}

pub(crate) fn upload_vec(x: Vec<f32>) -> Result<Tensor<f32>, GpuError> {
    api::copy_host_vec_to_device(&Arc::new(x))
        .sync()
        .map_err(GpuError::device)
}

pub(crate) fn upload_vec_2d(x: Vec<f32>, [n, d]: [usize; 2]) -> Result<Tensor<f32>, GpuError> {
    upload_vec(x)?.reshape(&[n, d]).map_err(GpuError::device)
}
