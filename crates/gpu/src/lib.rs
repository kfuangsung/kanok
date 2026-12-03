//! CUDA versions of [kanok]'s algorithms.
//!
//! Kernels are written in Rust with [cuTile] and compiled for the GPU the first
//! time they run, by NVIDIA's `tileiras` (pip package `nvidia-cuda-tileiras`, or a
//! CUDA 13.3+ toolkit). Set `CUTILE_TILEIRAS_PATH` if it isn't on the `PATH`.
//!
//! [kanok]: https://github.com/kfuangsung/kanok
//! [cuTile]: https://github.com/NVIDIA/cuda-rust

#[cfg(test)]
mod bench;
mod device;
mod error;
mod gemm;
mod index;
mod kmeans;
mod neighbors;
mod pca;
mod rows;

pub use device::is_available;
pub use error::GpuError;
pub use gemm::gemm;
pub use index::FlatIndex;
pub use kanok_core::Metric;
pub use kmeans::kmeans;
pub use neighbors::knn;
pub use pca::pca;
