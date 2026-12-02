//! Lasso regression (L1-penalized least squares) by coordinate descent.

use ndarray::parallel::prelude::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use super::LinearModel;
use super::data::{check_non_negative, check_xy};
use crate::KanokError;
use crate::optim::max_abs;

/// Minimizes `(1/2n)‖y − Xw − b‖² + α‖w‖₁`, scikit-learn's `Lasso` objective.
///
/// Cyclic coordinate descent: each step solves for one coefficient exactly,
/// holding the others fixed, which for the L1 penalty is a soft-threshold.
/// The L1 penalty sets many coefficients to exactly zero.
///
/// Stopping follows scikit-learn: before the first sweep, and once the
/// largest coefficient change in a sweep is small relative to the largest
/// coefficient (or on the last
/// iteration), compute the duality gap and stop when it is below
/// `tol · ‖y‖²`. The gap bounds how far the objective is from its optimum.
#[derive(Debug, Clone)]
pub struct Lasso {
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
}

impl Default for Lasso {
    fn default() -> Self {
        Self {
            alpha: 1.,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
        }
    }
}

impl Lasso {
    pub fn new() -> Self {
        Self::default()
    }

    /// L1 strength `α ≥ 0` (default 1.0). Larger gives fewer non-zero coefficients.
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Most sweeps over the coefficients (default 1000).
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Duality-gap tolerance, relative to `‖y‖²` (default 1e-4).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    pub fn fit(&self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<LinearModel, KanokError> {
        check_xy(x, y)?;
        check_non_negative("alpha", self.alpha)?;
        check_non_negative("tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(KanokError::InvalidParameter("max_iter must be > 0".into()));
        }
        // Centering and transposing in one pass: no centered n × d copy.
        let (x_offset, y_offset) = if self.fit_intercept {
            (
                x.mean_axis(Axis(0)).expect("x has samples"),
                y.mean().expect("y has samples"),
            )
        } else {
            (Array1::zeros(x.ncols()), 0.)
        };
        let cols = centered_columns(x, &x_offset);
        let yc = &y - y_offset;
        let (coef, n_iter, converged) = coordinate_descent(
            cols.view(),
            yc.view(),
            self.alpha * x.nrows() as f64,
            self.max_iter,
            self.tol,
        );
        let intercept = y_offset - x_offset.dot(&coef);
        Ok(LinearModel {
            coef,
            intercept,
            n_iter,
            converged,
        })
    }
}

/// `(X − x̄)ᵀ` as a `d × n` row-major array, built in one cache-blocked pass:
/// each block of `BLOCK` samples stays in cache while every feature's slice of
/// the output is written contiguously. Blocks write disjoint columns of the
/// output, so they run in parallel.
fn centered_columns(x: ArrayView2<f64>, offset: &Array1<f64>) -> Array2<f64> {
    const BLOCK: usize = 64;
    let (n, d) = x.dim();
    let mut cols = Array2::<f64>::zeros((d, n));
    cols.axis_chunks_iter_mut(Axis(1), BLOCK)
        .into_par_iter()
        .enumerate()
        .for_each(|(b, mut out)| {
            let rows = x.slice(s![b * BLOCK..(b * BLOCK + out.ncols()), ..]);
            for j in 0..d {
                for (o, &v) in out.row_mut(j).iter_mut().zip(rows.column(j)) {
                    *o = v - offset[j];
                }
            }
        });
    cols
}

/// Minimizes `½‖y − Xw‖² + l1‖w‖₁` (the objective above times `n`).
/// Returns `(w, sweeps, converged)`.
///
/// `cols` holds one contiguous row per feature (`Xᵀ`), so each coordinate step
/// reads memory in order.
fn coordinate_descent(
    cols: ArrayView2<f64>,
    y: ArrayView1<f64>,
    l1: f64,
    max_iter: usize,
    tol: f64,
) -> (Array1<f64>, usize, bool) {
    let d = cols.nrows();
    let norms: Array1<f64> = cols.rows().into_iter().map(|c| c.dot(&c)).collect();
    let gap_tol = tol * y.dot(&y);

    let mut w = Array1::<f64>::zeros(d);
    let mut residual = y.to_owned(); // y − Xw, kept up to date
    if duality_gap(cols, y, &w, &residual, l1) <= gap_tol {
        return (w, 0, true); // w = 0 is already optimal
    }
    for sweep in 0..max_iter {
        let (mut w_max, mut dw_max) = (0f64, 0f64);
        for j in 0..d {
            if norms[j] == 0. {
                continue; // constant feature after centering: coefficient stays 0
            }
            let col = cols.row(j);
            let w_old = w[j];
            // ρ = x_jᵀ (residual + x_j w_j): the fit of feature j to what's left
            // of y once every other feature has done its part.
            let rho = col.dot(&residual) + w_old * norms[j];
            let w_new = soft_threshold(rho, l1) / norms[j];
            if w_new != w_old {
                residual.scaled_add(w_old - w_new, &col);
                w[j] = w_new;
            }
            dw_max = dw_max.max((w_new - w_old).abs());
            w_max = w_max.max(w_new.abs());
        }
        let last = sweep + 1 == max_iter;
        if (w_max == 0. || dw_max / w_max <= tol || last)
            && duality_gap(cols, y, &w, &residual, l1) <= gap_tol
        {
            return (w, sweep + 1, true);
        }
    }
    (w, max_iter, false)
}

/// `sign(ρ)·max(|ρ| − λ, 0)`: the exact one-coordinate L1 solution.
fn soft_threshold(rho: f64, lambda: f64) -> f64 {
    rho.signum() * (rho.abs() - lambda).max(0.)
}

/// Duality gap of `½‖y − Xw‖² + l1‖w‖₁` at `w` (residual `r = y − Xw`).
///
/// Scales `r` into the dual feasible set `‖Xᵀθ‖∞ ≤ l1` and compares the
/// primal and dual objectives; zero exactly at the optimum.
fn duality_gap(
    cols: ArrayView2<f64>,
    y: ArrayView1<f64>,
    w: &Array1<f64>,
    r: &Array1<f64>,
    l1: f64,
) -> f64 {
    let dual_norm = max_abs(&cols.dot(r));
    let r_norm2 = r.dot(r);
    let (scale, mut gap) = if dual_norm > l1 {
        let scale = l1 / dual_norm;
        (scale, 0.5 * r_norm2 * (1. + scale * scale))
    } else {
        (1., r_norm2)
    };
    gap += l1 * w.iter().map(|v| v.abs()).sum::<f64>() - scale * r.dot(&y);
    gap
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_model::LinearRegression;
    use crate::linear_model::testdata::regression_data;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    /// Optimality (subgradient) conditions of the Lasso on centered data:
    /// |x_jᵀ r| / n ≤ α where w_j = 0, and = α·sign(w_j) otherwise.
    fn check_kkt(x: &Array2<f64>, y: &Array1<f64>, m: &LinearModel, alpha: f64, eps: f64) {
        let n = x.nrows() as f64;
        let r = y - &(x.dot(&m.coef) + m.intercept);
        let corr = x.t().dot(&(&r - r.mean().unwrap())) / n;
        for (j, (&c, &wj)) in corr.iter().zip(&m.coef).enumerate() {
            if wj == 0. {
                assert!(c.abs() <= alpha + eps, "feature {j}: |corr| {c} > alpha");
            } else {
                assert_abs_diff_eq!(c, alpha * wj.signum(), epsilon = eps);
            }
        }
    }

    #[test]
    fn satisfies_optimality_conditions_and_is_sparse() {
        let (x, y, _) = regression_data(200, 8, 11);
        let alpha = 0.5;
        let m = Lasso::new()
            .alpha(alpha)
            .tol(1e-12)
            .max_iter(100_000)
            .fit(x.view(), y.view())
            .unwrap();
        assert!(m.converged);
        check_kkt(&x, &y, &m, alpha, 1e-6);
        assert!(
            m.coef.iter().any(|&c| c == 0.),
            "expected some zero coefficients: {}",
            m.coef
        );
    }

    #[test]
    fn alpha_zero_is_least_squares() {
        let (x, y, _) = regression_data(100, 4, 12);
        let ols = LinearRegression::new().fit(x.view(), y.view()).unwrap();
        let m = Lasso::new()
            .alpha(0.)
            .tol(1e-14)
            .max_iter(100_000)
            .fit(x.view(), y.view())
            .unwrap();
        assert_abs_diff_eq!(m.coef, ols.coef, epsilon = 1e-7);
    }

    #[test]
    fn large_alpha_gives_all_zeros() {
        let (x, y, _) = regression_data(50, 3, 13);
        let m = Lasso::new().alpha(1e6).fit(x.view(), y.view()).unwrap();
        assert_eq!(m.coef, Array1::<f64>::zeros(3));
        assert_abs_diff_eq!(m.intercept, y.mean().unwrap(), epsilon = 1e-12);
        assert_eq!(m.n_iter, 0); // optimal before the first sweep
    }

    #[test]
    fn reports_non_convergence() {
        let (x, y, _) = regression_data(100, 6, 14);
        let m = Lasso::new()
            .alpha(0.01)
            .tol(0.)
            .max_iter(2)
            .fit(x.view(), y.view())
            .unwrap();
        assert!(!m.converged);
        assert_eq!(m.n_iter, 2);
    }

    #[test]
    fn soft_threshold_cases() {
        assert_eq!(soft_threshold(3., 1.), 2.);
        assert_eq!(soft_threshold(-3., 1.), -2.);
        assert_eq!(soft_threshold(0.5, 1.), 0.);
        let x = array![[1.], [2.]];
        assert!(
            Lasso::new()
                .max_iter(0)
                .fit(x.view(), array![1., 2.].view())
                .is_err()
        );
    }
}
