//! Ridge regression (L2-penalized least squares).

use faer::Mat;
use ndarray::{Array1, ArrayView1, ArrayView2};

use super::LinearModel;
use super::data::{Centered, check_non_negative, check_xy};
use crate::KanokError;
use crate::linalg::{as_faer, cholesky_solve, column, to_array1};

/// Minimizes `‖y − Xw − b‖² + α‖w‖²`, scikit-learn's `Ridge` objective.
///
/// Solved in closed form by Cholesky: `(XᵀX + αI) w = Xᵀy` when there are at
/// least as many samples as features, otherwise the equivalent dual system
/// `(XXᵀ + αI) a = y`, `w = Xᵀa`, which is smaller. If the system is singular
/// (only possible with `α = 0`), falls back to the SVD solution, as
/// scikit-learn does.
#[derive(Debug, Clone)]
pub struct Ridge {
    alpha: f64,
    fit_intercept: bool,
}

impl Default for Ridge {
    fn default() -> Self {
        Self {
            alpha: 1.,
            fit_intercept: true,
        }
    }
}

impl Ridge {
    pub fn new() -> Self {
        Self::default()
    }

    /// Regularization strength `α ≥ 0` (default 1.0). Larger shrinks coefficients more.
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    pub fn fit(&self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<LinearModel, KanokError> {
        check_xy(x, y)?;
        check_non_negative("alpha", self.alpha)?;
        let data = Centered::new(x, y, self.fit_intercept);
        let xf = as_faer(&data.x);
        let yf = column(data.y.view());
        let (n, d) = (x.nrows(), x.ncols());

        let solved = if n >= d {
            let mut gram = xf.transpose() * xf; // d × d
            add_to_diagonal(&mut gram, self.alpha);
            cholesky_solve(gram.as_ref(), (xf.transpose() * &yf).as_ref())
                .map(|w| to_array1(w.as_ref()))
        } else {
            let mut kernel = xf * xf.transpose(); // n × n
            add_to_diagonal(&mut kernel, self.alpha);
            cholesky_solve(kernel.as_ref(), yf.as_ref())
                .map(|a| to_array1((xf.transpose() * &a).as_ref()))
        };
        let coef = match solved {
            Ok(coef) => coef,
            Err(_) => ridge_svd(xf, yf.as_ref(), self.alpha)?,
        };
        let intercept = data.intercept(&coef);
        Ok(LinearModel {
            coef,
            intercept,
            n_iter: 0,
            converged: true,
        })
    }
}

fn add_to_diagonal(m: &mut Mat<f64>, value: f64) {
    for i in 0..m.nrows().min(m.ncols()) {
        m[(i, i)] += value;
    }
}

/// `w = V · diag(s / (s² + α)) · Uᵀ y`.
///
/// Skips singular values at or below `max(1e-15, ε · max(n, d) · σ_max)`:
/// scikit-learn's absolute 1e-15 cutoff (`_solve_svd`), plus a relative one so
/// that with `α = 0` a numerically zero direction (e.g. a duplicated column)
/// is dropped instead of divided by, matching least squares.
fn ridge_svd(
    x: faer::MatRef<'_, f64>,
    y: faer::MatRef<'_, f64>,
    alpha: f64,
) -> Result<Array1<f64>, KanokError> {
    let svd = x
        .thin_svd()
        .map_err(|e| KanokError::Numerical(format!("SVD did not converge: {e:?}")))?;
    let s = svd.S().column_vector();
    let s_max = if s.nrows() == 0 { 0. } else { s[0] };
    let cutoff = (f64::EPSILON * x.nrows().max(x.ncols()) as f64 * s_max).max(1e-15);
    let mut uty = svd.U().transpose() * y;
    for i in 0..uty.nrows() {
        uty[(i, 0)] *= if s[i] > cutoff {
            s[i] / (s[i] * s[i] + alpha)
        } else {
            0.
        };
    }
    Ok(to_array1((svd.V() * &uty).as_ref()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_model::LinearRegression;
    use crate::linear_model::testdata::{regression_data, uniform};
    use approx::assert_abs_diff_eq;
    use ndarray::{Array2, array};

    /// The ridge objective's gradient at `w`: −2Xᵀ(y − Xw) + 2αw (centered data).
    fn gradient(x: &Array2<f64>, y: &Array1<f64>, w: &Array1<f64>, alpha: f64) -> Array1<f64> {
        let xm = x.mean_axis(ndarray::Axis(0)).unwrap();
        let xc = x - &xm;
        let yc = y - y.mean().unwrap();
        -2. * xc.t().dot(&(yc - xc.dot(w))) + 2. * alpha * w
    }

    #[test]
    fn primal_solution_is_stationary() {
        let (x, y, _) = regression_data(100, 6, 3);
        let m = Ridge::new().alpha(2.5).fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(
            gradient(&x, &y, &m.coef, 2.5),
            Array1::zeros(6),
            epsilon = 1e-9
        );
    }

    #[test]
    fn dual_matches_primal_when_wide() {
        // n < d uses the dual system; check against the stationarity condition.
        let mut next = uniform(4);
        let x = Array2::from_shape_simple_fn((8, 20), &mut next);
        let y = Array1::from_shape_simple_fn(8, &mut next);
        let m = Ridge::new().alpha(0.7).fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(
            gradient(&x, &y, &m.coef, 0.7),
            Array1::zeros(20),
            epsilon = 1e-9
        );
    }

    #[test]
    fn alpha_zero_is_least_squares_even_when_singular() {
        let (x, y, _) = regression_data(50, 3, 5);
        let ols = LinearRegression::new().fit(x.view(), y.view()).unwrap();
        let r = Ridge::new().alpha(0.).fit(x.view(), y.view()).unwrap();
        assert_abs_diff_eq!(r.coef, ols.coef, epsilon = 1e-9);

        // Duplicate column: XᵀX is singular, so Cholesky fails and SVD takes over.
        let xd = array![[1., 1.], [2., 2.], [3., 3.], [4., 4.]];
        let yd = array![2., 4., 6., 8.];
        let r = Ridge::new().alpha(0.).fit(xd.view(), yd.view()).unwrap();
        assert_abs_diff_eq!(r.coef, array![1., 1.], epsilon = 1e-9);

        // Duplicated column among others: rounding can make XᵀX factor anyway.
        let (x, y, _) = regression_data(80, 4, 8);
        let mut xdup = ndarray::Array2::zeros((80, 5));
        xdup.slice_mut(ndarray::s![.., ..4]).assign(&x);
        xdup.column_mut(4).assign(&x.column(0));
        let ols = LinearRegression::new().fit(xdup.view(), y.view()).unwrap();
        let r = Ridge::new().alpha(0.).fit(xdup.view(), y.view()).unwrap();
        assert_abs_diff_eq!(r.coef, ols.coef, epsilon = 1e-8);
    }

    #[test]
    fn large_alpha_shrinks_to_mean() {
        let (x, y, _) = regression_data(50, 3, 6);
        let m = Ridge::new().alpha(1e12).fit(x.view(), y.view()).unwrap();
        assert!(m.coef.iter().all(|c| c.abs() < 1e-8));
        assert_abs_diff_eq!(m.intercept, y.mean().unwrap(), epsilon = 1e-6);
    }

    #[test]
    fn rejects_negative_alpha() {
        let (x, y, _) = regression_data(10, 2, 7);
        assert!(Ridge::new().alpha(-1.).fit(x.view(), y.view()).is_err());
    }
}
