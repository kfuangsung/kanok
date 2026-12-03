//! Gaussian process regression: [`GaussianProcessRegressor`] matches
//! scikit-learn's for the kernel `ConstantKernel · (RBF | Matern) + WhiteKernel`.
//!
//! A Gaussian process says that function values at any set of points are
//! jointly normal, with covariance given by a kernel `k(a, b)`. Conditioning
//! on the training data gives, at a new point `x`,
//!
//! ```text
//! mean(x) = k(x, X) K⁻¹ y        var(x) = k(x, x) − k(x, X) K⁻¹ k(X, x)
//! ```
//!
//! with `K = k(X, X) + (noise + alpha) I`, handled through its Cholesky factor
//! (Rasmussen & Williams, algorithm 2.1). The kernel's variance, length scales
//! and noise are chosen by maximizing the marginal likelihood of the data.

mod gpr;
mod kernel;

pub use gpr::{Bounds, GaussianProcessRegressor, GprModel, Hyperparameters, PointPrediction};
pub use kernel::Kernel;

#[cfg(test)]
mod tests;
