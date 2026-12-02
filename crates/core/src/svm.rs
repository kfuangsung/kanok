//! Support vector machines: [`Svc`] and [`Svr`] solve the same problems as
//! scikit-learn's `SVC` and `SVR` (libsvm's C-SVC and ε-SVR).
//!
//! A kernel SVM looks for `f(x) = Σ βᵢ K(xᵢ, x) − ρ`. Its dual problem, written
//! in signed coefficients `β = y·α`, is a quadratic program over a box with
//! one equality constraint:
//!
//! ```text
//! minimize ½ βᵀKβ + qᵀβ   subject to   loᵢ ≤ βᵢ ≤ hiᵢ,   Σ βᵢ = 0
//! ```
//!
//! For classification `q = −y` and the box is `[0, C]` for the positive class
//! and `[−C, 0]` for the negative one. Points with `β = 0` don't matter to `f`;
//! the others are the support vectors. SMO (`smo`) solves it two coefficients
//! at a time.
//!
//! Differences from libsvm: kernel values are kept in `f64` (libsvm stores
//! them as `float`), so iteration counts and last digits differ, and a kernel
//! value that overflows is an error.

mod kernel;
mod rows;
mod smo;
mod svc;
mod svr;

pub use kernel::Kernel;
pub use svc::{Svc, SvcModel};
pub use svr::{Svr, SvrModel};

#[cfg(test)]
mod tests;
