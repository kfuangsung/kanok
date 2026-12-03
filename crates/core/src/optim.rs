//! First-order minimizers with a backtracking (Armijo) line search.
//!
//! [`gradient_descent`] is shared by the models that offer a gradient-descent
//! solver. The step size adapts on its own: each iteration first tries twice
//! the last accepted step, then halves it until the objective decreases
//! enough. No learning rate to tune.
//!
//! [`minimize_bounded`] is a quasi-Newton method for a handful of variables
//! with box bounds (Gaussian process hyperparameters, acquisition functions).

use ndarray::Array1;

use crate::linalg::Cholesky;

/// Stopping rules for [`gradient_descent`].
#[derive(Debug, Clone, Copy)]
pub struct GdOptions {
    /// Most iterations (accepted steps) to take.
    pub max_iter: usize,
    /// Converged once the largest absolute gradient entry is at most `tol`.
    pub tol: f64,
}

/// Result of [`gradient_descent`] and [`minimize_bounded`].
#[derive(Debug, Clone)]
pub struct GdResult {
    pub x: Array1<f64>,
    pub value: f64,
    pub n_iter: usize,
    /// False when the iterations ran out, and also when no step lowers `f` any
    /// more because of rounding (common near the optimum of a noisy `f`).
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

/// Stopping rules for [`minimize_bounded`].
#[derive(Debug, Clone, Copy)]
pub struct BoundedOptions {
    /// Most iterations (accepted steps) to take.
    pub max_iter: usize,
    /// Converged once no entry of the projected gradient exceeds this.
    pub grad_tol: f64,
    /// Converged once a step lowers `f` by at most `f_tol · max(|f|, 1)`.
    pub f_tol: f64,
}

impl Default for BoundedOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            grad_tol: 1e-5,
            f_tol: 1e-9,
        }
    }
}

/// How far `x − g` is from `x` after clipping to the bounds: zero exactly at
/// points where no feasible direction descends.
pub(crate) fn projected_gradient(
    x: &Array1<f64>,
    g: &Array1<f64>,
    bounds: &[(f64, f64)],
) -> Array1<f64> {
    Array1::from_shape_fn(x.len(), |i| {
        x[i] - (x[i] - g[i]).clamp(bounds[i].0, bounds[i].1)
    })
}

/// Minimizes `f` (value and gradient) over the box `bounds`, from `x0` clipped
/// to it. Points where `f` is not finite are stepped back from.
///
/// Projected BFGS: variables at a bound that the gradient pushes outward are
/// held there, the others take the Newton step of a BFGS Hessian estimate, and
/// the step is clipped to the box and shortened until `f` decreases enough. If
/// that fails, a projected steepest-descent step is tried. The Hessian is
/// dense, so this is meant for tens of variables.
pub fn minimize_bounded<F>(
    mut f: F,
    x0: Array1<f64>,
    bounds: &[(f64, f64)],
    opts: BoundedOptions,
) -> GdResult
where
    F: FnMut(&Array1<f64>) -> (f64, Array1<f64>),
{
    let n = x0.len();
    assert_eq!(bounds.len(), n);
    let clip = |x: Array1<f64>| Array1::from_shape_fn(n, |i| x[i].clamp(bounds[i].0, bounds[i].1));
    let mut x = clip(x0);
    let (mut fx, mut g) = f(&x);
    let mut hess: Option<Vec<f64>> = None;
    let mut n_iter = 0;
    let mut converged = false;
    while fx.is_finite() && n_iter < opts.max_iter {
        if max_abs(&projected_gradient(&x, &g, bounds)) <= opts.grad_tol {
            converged = true;
            break;
        }
        let free: Vec<usize> = (0..n)
            .filter(|&i| !(x[i] <= bounds[i].0 && g[i] > 0. || x[i] >= bounds[i].1 && g[i] < 0.))
            .collect();
        let newton = hess.as_ref().and_then(|b| newton_step(b, &g, &free));
        let mut accepted = None;
        if let Some(d) = newton {
            accepted = line_search(&mut f, &clip, &x, fx, &g, &d, 20);
        }
        if accepted.is_none() {
            hess = None;
            // The first step has no scale to go by: move by at most 1.
            let d = -&g / max_abs(&g).max(1.);
            accepted = line_search(&mut f, &clip, &x, fx, &g, &d, 50);
        }
        let Some((x_new, f_new, g_new)) = accepted else {
            break;
        };
        n_iter += 1;
        update_hessian(&mut hess, &(&x_new - &x), &(&g_new - &g));
        let decrease = fx - f_new;
        (x, fx, g) = (x_new, f_new, g_new);
        if decrease <= opts.f_tol * fx.abs().max(1.) {
            converged = true;
            break;
        }
    }
    if !converged && fx.is_finite() {
        converged = max_abs(&projected_gradient(&x, &g, bounds)) <= opts.grad_tol;
    }
    GdResult {
        x,
        value: fx,
        n_iter,
        converged,
    }
}

/// Solves `B d = −g` on the free variables; the others don't move.
fn newton_step(hess: &[f64], g: &Array1<f64>, free: &[usize]) -> Option<Array1<f64>> {
    let (n, m) = (g.len(), free.len());
    let sub = free
        .iter()
        .flat_map(|&j| free.iter().map(move |&i| hess[j * n + i]))
        .collect();
    let chol = Cholesky::new(sub, m).ok()?;
    let mut rhs: Vec<f64> = free.iter().map(|&i| -g[i]).collect();
    chol.solve(&mut rhs);
    let mut d = Array1::zeros(n);
    for (&i, v) in free.iter().zip(rhs) {
        d[i] = v;
    }
    d.iter().all(|v| v.is_finite()).then_some(d)
}

type Point = (Array1<f64>, f64, Array1<f64>);

/// Backtracks along the clipped path `x + t d` until `f` decreases enough.
fn line_search<F>(
    f: &mut F,
    clip: &impl Fn(Array1<f64>) -> Array1<f64>,
    x: &Array1<f64>,
    fx: f64,
    g: &Array1<f64>,
    d: &Array1<f64>,
    max_tries: usize,
) -> Option<Point>
where
    F: FnMut(&Array1<f64>) -> (f64, Array1<f64>),
{
    let mut t = 1.;
    for _ in 0..max_tries {
        let x_new = clip(x + &(t * d));
        let slope = g.dot(&(&x_new - x));
        if x_new == *x {
            return None;
        }
        if slope >= 0. {
            t *= 0.5; // clipping undid the descent; shorter steps clip less
            continue;
        }
        let (f_new, g_new) = f(&x_new);
        let finite = f_new.is_finite() && g_new.iter().all(|v| v.is_finite());
        if finite && sufficient_decrease(fx, f_new, -ARMIJO_C * slope) {
            return Some((x_new, f_new, g_new));
        }
        // Minimum of the parabola through f(x), its slope and f(x_new).
        let quad = -0.5 * slope / (f_new - fx - slope);
        t *= if finite && quad.is_finite() {
            quad.clamp(0.1, 0.5)
        } else {
            0.5
        };
    }
    None
}

/// BFGS update of the Hessian estimate, with Powell's damping so it stays
/// positive definite where `f` curves down.
fn update_hessian(hess: &mut Option<Vec<f64>>, s: &Array1<f64>, y: &Array1<f64>) {
    let n = s.len();
    let (ss, sy) = (s.dot(s), s.dot(y));
    let b = hess.get_or_insert_with(|| {
        let scale = if sy > 1e-10 * ss {
            y.dot(y) / sy
        } else {
            (y.dot(y) / ss).sqrt().max(1e-8)
        };
        let mut b = vec![0.; n * n];
        for i in 0..n {
            b[i * n + i] = scale;
        }
        b
    });
    let bs = Array1::from_shape_fn(n, |i| (0..n).map(|j| b[j * n + i] * s[j]).sum());
    let sbs = s.dot(&bs);
    if !(sbs > 0. && sbs.is_finite() && sy.is_finite()) {
        *hess = None;
        return;
    }
    let theta = if sy >= 0.2 * sbs {
        1.
    } else {
        0.8 * sbs / (sbs - sy)
    };
    let r = theta * y + (1. - theta) * &bs;
    let sr = s.dot(&r);
    for j in 0..n {
        for i in 0..n {
            b[j * n + i] += r[i] * r[j] / sr - bs[i] * bs[j] / sbs;
        }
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

    /// f(x) = ½ (x − c)ᵀ A (x − c) with a coupled, ill-conditioned A.
    fn quadratic(c: [f64; 2]) -> impl Fn(&Array1<f64>) -> (f64, Array1<f64>) {
        move |x| {
            let (u, v) = (x[0] - c[0], x[1] - c[1]);
            let g = array![100. * u + 9. * v, 9. * u + v];
            (0.5 * (u * g[0] + v * g[1]), g)
        }
    }

    fn tight() -> BoundedOptions {
        BoundedOptions {
            grad_tol: 1e-9,
            f_tol: 0.,
            ..Default::default()
        }
    }

    #[test]
    fn bounded_quadratic_interior_face_and_corner() {
        let cases = [
            // interior
            ([1., -2.], [(-5., 5.), (-5., 5.)], array![1., -2.]),
            // x1 stops at 0; then 100 (x0 − 1) + 9 · 2 = 0
            ([1., -2.], [(-5., 5.), (0., 5.)], array![0.82, 0.]),
            // both stop at their bounds
            ([1., -2.], [(2., 5.), (0., 5.)], array![2., 0.]),
            // fixed variable (lo = hi)
            ([1., -2.], [(0.5, 0.5), (-5., 5.)], array![0.5, 2.5]),
            // unbounded
            (
                [1., -2.],
                [(f64::NEG_INFINITY, f64::INFINITY); 2],
                array![1., -2.],
            ),
        ];
        for (c, bounds, want) in cases {
            for x0 in [array![4., 4.], array![-9., 9.], array![2., 0.]] {
                let res = minimize_bounded(quadratic(c), x0, &bounds, tight());
                assert!(res.converged, "{bounds:?}");
                assert_abs_diff_eq!(res.x, want, epsilon = 1e-7);
            }
        }
    }

    #[test]
    fn bounded_rosenbrock() {
        let f = |x: &Array1<f64>| {
            let (a, b) = (1. - x[0], x[1] - x[0] * x[0]);
            (
                a * a + 100. * b * b,
                array![-2. * a - 400. * x[0] * b, 200. * b],
            )
        };
        let opts = BoundedOptions {
            max_iter: 500,
            ..tight()
        };
        let x0 = || array![-1.2, 1.];
        let res = minimize_bounded(f, x0(), &[(-2., 2.), (-2., 2.)], opts);
        assert!(res.converged);
        assert_abs_diff_eq!(res.x, array![1., 1.], epsilon = 1e-6);
        assert!(res.n_iter < 100, "{}", res.n_iter);
        // With x0 ≤ 0.5 the minimum is on that face, at (0.5, 0.25).
        let res = minimize_bounded(f, x0(), &[(-2., 0.5), (-2., 2.)], opts);
        assert!(res.converged);
        assert_abs_diff_eq!(res.x, array![0.5, 0.25], epsilon = 1e-6);
    }

    #[test]
    fn bounded_steps_back_from_infinite_values() {
        // Finite only for x > 0: f = x − ln x, minimum at 1.
        let f = |x: &Array1<f64>| {
            if x[0] <= 0. {
                (f64::INFINITY, array![f64::NAN])
            } else {
                (x[0] - x[0].ln(), array![1. - 1. / x[0]])
            }
        };
        let res = minimize_bounded(f, array![8.], &[(-10., 10.)], tight());
        assert!(res.converged);
        assert_abs_diff_eq!(res.x, array![1.], epsilon = 1e-7);
        // An infinite start cannot be improved on, and is reported.
        let res = minimize_bounded(f, array![-1.], &[(-10., 10.)], tight());
        assert!(!res.converged && res.value.is_infinite());
    }
}
