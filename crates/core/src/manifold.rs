//! Manifold learning: low-dimensional maps of high-dimensional data.

mod sparse;
#[cfg(test)]
mod tests;
mod tree;
mod tsne;
mod umap;

pub use sparse::Sparse;
pub use tsne::{Tsne, TsneInit, TsneMethod, TsneModel};
pub use umap::{Umap, UmapInit, UmapModel};

pub use crate::Metric;
