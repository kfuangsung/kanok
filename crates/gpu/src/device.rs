use std::sync::Arc;

use cutile::prelude::*;
use ndarray::ArrayView2;

use crate::GpuError;

/// Whether a CUDA device can be used.
pub fn is_available() -> bool {
    api::zeros::<f32>(&[1]).sync().is_ok()
}

/// Copies a matrix to the GPU, row-major.
pub(crate) fn upload(x: ArrayView2<f32>) -> Result<Tensor<f32>, GpuError> {
    let (n, d) = x.dim();
    let host = Arc::new(x.as_standard_layout().iter().copied().collect::<Vec<f32>>());
    api::copy_host_vec_to_device(&host)
        .sync()
        .map_err(GpuError::device)?
        .reshape(&[n, d])
        .map_err(GpuError::device)
}

pub(crate) fn upload_vec(x: Vec<f32>) -> Result<Tensor<f32>, GpuError> {
    api::copy_host_vec_to_device(&Arc::new(x))
        .sync()
        .map_err(GpuError::device)
}

pub(crate) fn upload_vec_2d(x: Vec<f32>, [n, d]: [usize; 2]) -> Result<Tensor<f32>, GpuError> {
    upload_vec(x)?.reshape(&[n, d]).map_err(GpuError::device)
}
