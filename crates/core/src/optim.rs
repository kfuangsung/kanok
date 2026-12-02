//! Gradient descent with a backtracking (Armijo) line search.
//!
//! Shared by the models that offer a gradient-descent solver. The step size
//! adapts on its own: each iteration first tries twice the last accepted step,
//! then halves it until the objective decreases enough. No learning rate to tune.

use ndarray::Array1;

/// Stopping rules for [`gradient_descent`].
#[derive(Debug, Clone, Copy)]
pub struct GdOptions {
    /// Most iterations (accepted steps) to take.
    pub max_iter: usize,
    /// Converged once the largest absolute gradient entry is at most `tol`.
    pub tol: f64,
}

/// Result of [`gradient_descent`].
#[derive(Debug, Clone)]
pub struct GdResult {
    pub x: Array1<f64>,
    pub value: f64,
    pub n_iter: usize,
    pub converged: bool,
}

/// Sufficient-decrease constant `c` in `f(x − t∇f) ≤ f(x) − c·t·‖∇f‖²`.
const ARMIJO_C: f64 = 1e-4;
/// Below this step size the line search gives up (no further progress possible).
const MIN_STEP: f64 = 1e-20;

/// Minimizes `f`, which returns `(value, gradient)` at a point, starting at `x0`.
pub fn gradient_descent<F>(mut f: F, x0: Array1<f64>, opts: GdOptions) -> GdResult
where
    F: FnMut(&Array1<f64>) -> (f64, Array1<f64>),
{
    let mut x = x0;
    let (mut fx, mut g) = f(&x);
    let mut step = 1.0;
    for n_iter in 0..opts.max_iter {
        if max_abs(&g) <= opts.tol {
            return GdResult {
                x,
                value: fx,
                n_iter,
                converged: true,
            };
        }
        let gg = g.dot(&g);
        let mut t = step * 2.;
        loop {
            let x_new = &x - &(t * &g);
            let (f_new, g_new) = f(&x_new);
            if f_new.is_finite() && sufficient_decrease(fx, f_new, ARMIJO_C * t * gg) {
                (x, fx, g, step) = (x_new, f_new, g_new, t);
                break;
            }
            t *= 0.5;
            if t < MIN_STEP {
                return GdResult {
                    x,
                    value: fx,
                    n_iter,
                    converged: false,
                };
            }
        }
    }
    let converged = max_abs(&g) <= opts.tol;
    GdResult {
        x,
        value: fx,
        n_iter: opts.max_iter,
        converged,
    }
}

/// Armijo test `f_new ≤ f − decrease`, with a few ulps of slack: near the
/// optimum the required decrease falls below float rounding in `f`, and a
/// strict test would reject every step even though the gradient still points
/// somewhere useful.
pub(crate) fn sufficient_decrease(f: f64, f_new: f64, decrease: f64) -> bool {
    f_new <= f - decrease + 4. * f64::EPSILON * f.abs()
}

pub(crate) fn max_abs(v: &Array1<f64>) -> f64 {
    v.iter().fold(0., |m, x| m.max(x.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn minimizes_ill_conditioned_quadratic() {
        // f(x) = ½ (x0 − 1)² + 50 (x1 + 2)², minimum at (1, −2).
        let f = |x: &Array1<f64>| {
            let (a, b) = (x[0] - 1., x[1] + 2.);
            (0.5 * a * a + 50. * b * b, array![a, 100. * b])
        };
        let res = gradient_descent(
            f,
            array![0., 0.],
            GdOptions {
                max_iter: 10_000,
                tol: 1e-10,
            },
        );
        assert!(res.converged);
        assert_abs_diff_eq!(res.x, array![1., -2.], epsilon = 1e-9);
    }

    #[test]
    fn reports_non_convergence() {
        let f = |x: &Array1<f64>| (x[0] * x[0], array![2. * x[0]]);
        let res = gradient_descent(
            f,
            array![1e6],
            GdOptions {
                max_iter: 0,
                tol: 1e-12,
            },
        );
        assert!(!res.converged);
        assert_eq!(res.n_iter, 0);
    }

    #[test]
    fn already_optimal_stops_immediately() {
        let f = |x: &Array1<f64>| (x[0] * x[0], array![2. * x[0]]);
        let res = gradient_descent(
            f,
            array![0.],
            GdOptions {
                max_iter: 10,
                tol: 1e-12,
            },
        );
        assert!(res.converged);
        assert_eq!(res.n_iter, 0);
    }
}
