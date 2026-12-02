//! Linear models with scikit-learn's objectives, so results can be checked
//! against it directly.
//!
//! | Model | Objective | Solver |
//! |---|---|---|
//! | [`LinearRegression`] | `‖y − Xw − b‖²` | SVD least squares, or gradient descent |
//! | [`Ridge`] | `‖y − Xw − b‖² + α‖w‖²` | Cholesky (SVD fallback) |
//! | [`Lasso`] | `(1/2n)‖y − Xw − b‖² + α‖w‖₁` | coordinate descent |
//! | [`LogisticRegression`] | `C·Σ logloss + ½‖w‖²` (binary) | Newton, or gradient descent |
//!
//! The intercept `b` is never penalized: regression models fit on centered
//! data and recover `b = ȳ − x̄·w` afterwards.

mod data;
mod lasso;
mod linear;
mod logistic;
mod ridge;
#[cfg(test)]
pub(crate) mod testdata;

use ndarray::{Array1, ArrayView1, ArrayView2};

pub use lasso::Lasso;
pub use linear::{LinearRegression, LinearSolver};
pub use logistic::{LogisticModel, LogisticRegression, LogisticSolver};
pub use ridge::Ridge;

use crate::KanokError;

/// A fitted linear regression model: `ŷ = X·coef + intercept`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearModel {
    pub coef: Array1<f64>,
    pub intercept: f64,
    /// Iterations the solver ran (0 for direct solvers).
    pub n_iter: usize,
    /// Whether an iterative solver met its tolerance (always true for direct solvers).
    pub converged: bool,
}

impl LinearModel {
    pub fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, KanokError> {
        data::check_features(x, self.coef.len())?;
        Ok(x.dot(&self.coef) + self.intercept)
    }

    /// Coefficient of determination R² of the predictions for `x` against `y`.
    pub fn score(&self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<f64, KanokError> {
        data::check_xy(x, y)?;
        Ok(r2_score(y, self.predict(x)?.view()))
    }
}

/// R² = 1 − SS_res / SS_tot, with scikit-learn's convention for constant `y_true`:
/// 1.0 for a perfect prediction, otherwise 0.0.
pub fn r2_score(y_true: ArrayView1<f64>, y_pred: ArrayView1<f64>) -> f64 {
    let mean = y_true.mean().unwrap_or(0.);
    let ss_res: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(t, p)| (t - p).powi(2))
        .sum();
    let ss_tot: f64 = y_true.iter().map(|t| (t - mean).powi(2)).sum();
    match (ss_res == 0., ss_tot == 0.) {
        (true, _) => 1.,
        (false, true) => 0.,
        _ => 1. - ss_res / ss_tot,
    }
}
