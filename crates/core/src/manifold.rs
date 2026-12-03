//! Manifold learning: low-dimensional maps of high-dimensional data.

#[cfg(test)]
mod tests;
mod tree;
mod tsne;

pub use tsne::{Tsne, TsneInit, TsneMethod, TsneModel};

/// How distances between rows are measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Metric {
    #[default]
    Euclidean,
    /// `1 − cos(a, b)`. A row of zeros has no direction and is rejected.
    Cosine,
}
