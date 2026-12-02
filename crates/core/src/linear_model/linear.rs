//! Ordinary least squares.

use ndarray::{Array1, ArrayView1, ArrayView2};

use super::LinearModel;
use super::data::{Centered, check_non_negative, check_xy};
use crate::KanokError;
use crate::linalg::{as_faer, column, lstsq_min_norm};
use crate::optim::{GdOptions, gradient_descent};

/// How [`LinearRegression`] solves for the coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearSolver {
    /// Direct minimum-norm least squares via SVD, like scikit-learn. Exact.
    #[default]
    Lstsq,
    /// Gradient descent on `(1/2n)‖y − Xw‖²`: iterative, for learning and
    /// comparison. Slow on badly scaled features; standardize them first.
    GradientDescent,
}

/// Ordinary least squares: minimizes `‖y − Xw − b‖²`.
#[derive(Debug, Clone)]
pub struct LinearRegression {
    fit_intercept: bool,
    solver: LinearSolver,
    max_iter: usize,
    tol: f64,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            solver: LinearSolver::Lstsq,
            max_iter: 10_000,
            tol: 1e-6,
        }
    }
}

impl LinearRegression {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fit an intercept (default true). Otherwise the line passes through the origin.
    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    pub fn solver(mut self, solver: LinearSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Gradient descent only: most iterations (default 10,000).
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Tolerance (default 1e-6, like scikit-learn). For [`LinearSolver::Lstsq`],
    /// singular values below `tol · σ_max` count as zero (scikit-learn passes it
    /// as `cond` to `scipy.linalg.lstsq`); for gradient descent, stop when every
    /// gradient entry is within `tol` of 0.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    pub fn fit(&self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<LinearModel, KanokError> {
        check_xy(x, y)?;
        check_non_negative("tol", self.tol)?;
        let data = Centered::new(x, y, self.fit_intercept);
        let (coef, n_iter, converged) = match self.solver {
            LinearSolver::Lstsq => {
                let coef =
                    lstsq_min_norm(as_faer(&data.x), column(data.y.view()).as_ref(), self.tol)?;
                (coef, 0, true)
            }
            LinearSolver::GradientDescent => {
                let n = x.nrows() as f64;
                let (xc, yc) = (data.x.view(), data.y.view());
                // f(w) = (1/2n)‖Xw − y‖², ∇f(w) = (1/n) Xᵀ(Xw − y)
                let objective = |w: &Array1<f64>| {
                    let r = xc.dot(w) - yc;
                    (r.dot(&r) / (2. * n), xc.t().dot(&r) / n)
                };
                let opts = GdOptions {
                    max_iter: self.max_iter,
                    tol: self.tol,
                };
                let res = gradient_descent(objective, Array1::zeros(x.ncols()), opts);
                (res.x, res.n_iter, res.converged)
            }
        };
        let intercept = data.intercept(&coef);
        Ok(LinearModel {
            coef,
            intercept,
            n_iter,
            converged,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_model::r2_score;
    use crate::linear_model::testdata::regression_data;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn recovers_exact_line_and_intercept() {
        let x = array![[0.], [1.], [2.], [3.]];
        let y = array![1., 3., 5., 7.]; // y = 2x + 1
        let m = LinearRegression::new().fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(m.coef, array![2.], epsilon = 1e-12);
        assert_abs_diff_eq!(m.intercept, 1., epsilon = 1e-12);
        assert_abs_diff_eq!(m.score(x.view(), y.view()).unwrap(), 1.);
    }

    #[test]
    fn without_intercept_fits_through_origin() {
        let x = array![[1.], [2.]];
        let y = array![3., 5.];
        let m = LinearRegression::new()
            .fit_intercept(false)
            .fit(x.view(), y.view())
            .unwrap();
        assert_eq!(m.intercept, 0.);
        assert_abs_diff_eq!(m.coef[0], 13. / 5., epsilon = 1e-12); // (1·3 + 2·5) / (1 + 4)
    }

    #[test]
    fn gradient_descent_matches_lstsq() {
        let (x, y, _) = regression_data(200, 5, 1);
        let exact = LinearRegression::new().fit(x.view(), y.view()).unwrap();
        let gd = LinearRegression::new()
            .solver(LinearSolver::GradientDescent)
            // Much tighter is below what a line search on f can resolve.
            .tol(1e-10)
            .fit(x.view(), y.view())
            .unwrap();
        assert!(gd.converged && gd.n_iter > 0);
        assert_abs_diff_eq!(gd.coef, exact.coef, epsilon = 1e-9);
        assert_abs_diff_eq!(gd.intercept, exact.intercept, epsilon = 1e-9);
    }

    #[test]
    fn noisy_data_close_to_truth() {
        let (x, y, w) = regression_data(500, 4, 2);
        let m = LinearRegression::new().fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(m.coef, w, epsilon = 0.01);
        assert_abs_diff_eq!(m.intercept, 3., epsilon = 0.01);
        assert!(r2_score(y.view(), m.predict(x.view()).unwrap().view()) > 0.999);
    }

    #[test]
    fn predict_checks_features() {
        let m = LinearRegression::new()
            .fit(
                array![[1., 2.], [3., 5.], [4., 4.]].view(),
                array![1., 2., 3.].view(),
            )
            .unwrap();
        assert!(matches!(
            m.predict(array![[1.]].view()),
            Err(KanokError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn r2_conventions() {
        assert_eq!(r2_score(array![1., 1.].view(), array![1., 1.].view()), 1.);
        assert_eq!(r2_score(array![1., 1.].view(), array![1., 2.].view()), 0.);
        assert_abs_diff_eq!(
            r2_score(array![1., 2., 3.].view(), array![2., 2., 2.].view()),
            0.
        );
    }
}
