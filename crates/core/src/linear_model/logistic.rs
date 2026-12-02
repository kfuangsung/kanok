//! Binary logistic regression with an L2 penalty.

use faer::Mat;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use super::data::{check_features, check_xy};
use crate::KanokError;
use crate::linalg::{as_faer, cholesky_solve, to_array1};
use crate::optim::{GdOptions, gradient_descent, max_abs, sufficient_decrease};

/// How [`LogisticRegression`] minimizes its objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogisticSolver {
    /// Newton's method with a backtracking line search: a few iterations,
    /// each solving a `(d + 1) × (d + 1)` system. Default.
    #[default]
    Newton,
    /// Gradient descent: many cheap iterations; for learning and comparison.
    GradientDescent,
}

/// Binary logistic regression, minimizing scikit-learn's objective
/// `C·Σ logloss_i + ½‖w‖²` (intercept not penalized).
///
/// Internally the objective is divided by `C·n` (as scikit-learn's solvers
/// do), so `tol` applies to the gradient of the *mean* log-loss plus
/// `‖w‖² / (2Cn)` and means the same thing as in scikit-learn.
#[derive(Debug, Clone)]
pub struct LogisticRegression {
    c: f64,
    fit_intercept: bool,
    solver: LogisticSolver,
    max_iter: usize,
    tol: f64,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self {
            c: 1.,
            fit_intercept: true,
            solver: LogisticSolver::Newton,
            max_iter: 100,
            tol: 1e-4,
        }
    }
}

/// A fitted binary logistic regression model.
#[derive(Debug, Clone, PartialEq)]
pub struct LogisticModel {
    pub coef: Array1<f64>,
    pub intercept: f64,
    pub n_iter: usize,
    pub converged: bool,
}

impl LogisticModel {
    /// Log-odds of class 1: `X·coef + intercept`.
    pub fn decision_function(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, KanokError> {
        check_features(x, self.coef.len())?;
        Ok(x.dot(&self.coef) + self.intercept)
    }

    /// Probability of class 1 for each row.
    pub fn predict_proba(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, KanokError> {
        Ok(self.decision_function(x)?.mapv(sigmoid))
    }

    /// Predicted class (true = class 1), i.e. probability > 0.5.
    pub fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<bool>, KanokError> {
        Ok(self.decision_function(x)?.mapv(|z| z > 0.))
    }
}

impl LogisticRegression {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inverse regularization strength `C > 0` (default 1.0). Smaller means stronger penalty.
    pub fn c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }

    pub fn fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    pub fn solver(mut self, solver: LogisticSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Most iterations (default 100, like scikit-learn).
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Stop when every gradient entry is within `tol` of 0 (default 1e-4).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Fits on labels `y` that are 0 or 1 (both must occur).
    pub fn fit(&self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<LogisticModel, KanokError> {
        check_xy(x, y)?;
        if !(self.c > 0. && self.c.is_finite()) {
            return Err(KanokError::InvalidParameter(format!(
                "C must be a finite number > 0, got {}",
                self.c
            )));
        }
        if !(self.tol >= 0. && self.tol.is_finite()) {
            return Err(KanokError::InvalidParameter(format!(
                "tol must be >= 0, got {}",
                self.tol
            )));
        }
        if y.iter().any(|&v| v != 0. && v != 1.) {
            return Err(KanokError::InvalidInput(
                "y must contain only 0 and 1".into(),
            ));
        }
        let positives = y.iter().filter(|&&v| v == 1.).count();
        if positives == 0 || positives == y.len() {
            return Err(KanokError::InvalidInput(
                "y must contain both classes 0 and 1".into(),
            ));
        }

        let problem = Problem::new(x, y, self.c, self.fit_intercept);
        let theta0 = Array1::zeros(problem.n_params());
        let (theta, n_iter, converged) = match self.solver {
            LogisticSolver::Newton => problem.newton(theta0, self.max_iter, self.tol)?,
            LogisticSolver::GradientDescent => {
                let opts = GdOptions {
                    max_iter: self.max_iter,
                    tol: self.tol,
                };
                let res = gradient_descent(|t| problem.value_grad(t), theta0, opts);
                (res.x, res.n_iter, res.converged)
            }
        };
        let d = x.ncols();
        let intercept = if self.fit_intercept { theta[d] } else { 0. };
        Ok(LogisticModel {
            coef: theta.slice(s![..d]).to_owned(),
            intercept,
            n_iter,
            converged,
        })
    }
}

/// The optimization problem over `θ = [w; b]` (`b` only with an intercept):
/// `f(θ) = (1/n) Σ [softplus(z_i) − y_i z_i] + ‖w‖² / (2Cn)`, `z = Xw + b`.
struct Problem<'a> {
    x: ArrayView2<'a, f64>,
    y: ArrayView1<'a, f64>,
    /// L2 weight on `w`: `1 / (C·n)`.
    l2: f64,
    fit_intercept: bool,
}

impl<'a> Problem<'a> {
    fn new(x: ArrayView2<'a, f64>, y: ArrayView1<'a, f64>, c: f64, fit_intercept: bool) -> Self {
        Self {
            x,
            y,
            l2: 1. / (c * x.nrows() as f64),
            fit_intercept,
        }
    }

    fn n_params(&self) -> usize {
        self.x.ncols() + usize::from(self.fit_intercept)
    }

    fn split<'t>(&self, theta: &'t Array1<f64>) -> (ArrayView1<'t, f64>, f64) {
        let d = self.x.ncols();
        let b = if self.fit_intercept { theta[d] } else { 0. };
        (theta.slice(s![..d]), b)
    }

    fn margins(&self, theta: &Array1<f64>) -> Array1<f64> {
        let (w, b) = self.split(theta);
        self.x.dot(&w) + b
    }

    fn value(&self, theta: &Array1<f64>, z: &Array1<f64>) -> f64 {
        let n = self.x.nrows() as f64;
        let (w, _) = self.split(theta);
        let loss: f64 = z
            .iter()
            .zip(&self.y)
            .map(|(&z, &y)| softplus(z) - y * z)
            .sum();
        loss / n + 0.5 * self.l2 * w.dot(&w)
    }

    fn value_grad(&self, theta: &Array1<f64>) -> (f64, Array1<f64>) {
        let n = self.x.nrows() as f64;
        let z = self.margins(theta);
        let residual = z.mapv(sigmoid) - self.y; // p − y
        let (w, _) = self.split(theta);
        let mut grad = Array1::zeros(self.n_params());
        let d = self.x.ncols();
        grad.slice_mut(s![..d])
            .assign(&(self.x.t().dot(&residual) / n + self.l2 * &w));
        if self.fit_intercept {
            grad[d] = residual.sum() / n;
        }
        (self.value(theta, &z), grad)
    }

    /// Hessian `(1/n) X̃ᵀ S X̃ + l2·I_w`, with `X̃ = [X, 1]` and `S = diag(p(1 − p))`.
    fn hessian(&self, theta: &Array1<f64>) -> Mat<f64> {
        let n = self.x.nrows() as f64;
        let p = self.margins(theta).mapv(sigmoid);
        // Rows of X̃ scaled by sqrt(p(1 − p) / n), so the Hessian is one Gram product.
        let scale = p.mapv(|p| (p * (1. - p) / n).sqrt());
        let d = self.x.ncols();
        let mut xs = Array2::<f64>::zeros((self.x.nrows(), self.n_params()));
        xs.slice_mut(s![.., ..d])
            .assign(&(&self.x * &scale.view().insert_axis(Axis(1))));
        if self.fit_intercept {
            xs.column_mut(d).assign(&scale);
        }
        let xs = xs.into();
        let xf = as_faer(&xs);
        let mut h = xf.transpose() * xf;
        for j in 0..d {
            h[(j, j)] += self.l2;
        }
        h
    }

    /// Newton's method with Armijo backtracking. Returns `(θ, iterations, converged)`.
    fn newton(
        &self,
        mut theta: Array1<f64>,
        max_iter: usize,
        tol: f64,
    ) -> Result<(Array1<f64>, usize, bool), KanokError> {
        let (mut f, mut g) = self.value_grad(&theta);
        for iter in 0..max_iter {
            if max_abs(&g) <= tol {
                return Ok((theta, iter, true));
            }
            let h = self.hessian(&theta);
            let gm = Mat::from_fn(g.len(), 1, |i, _| g[i]);
            // A Hessian that is numerically singular (e.g. separable data with
            // tiny probabilities) falls back to a gradient step.
            let step = match cholesky_solve(h.as_ref(), gm.as_ref()) {
                Ok(dir) => to_array1(dir.as_ref()),
                Err(_) => g.clone(),
            };
            let slope = g.dot(&step);
            let mut t = 1.;
            loop {
                let candidate = &theta - &(t * &step);
                let (f_new, g_new) = self.value_grad(&candidate);
                if f_new.is_finite() && sufficient_decrease(f, f_new, 1e-4 * t * slope) {
                    (theta, f, g) = (candidate, f_new, g_new);
                    break;
                }
                t *= 0.5;
                if t < 1e-20 {
                    return Ok((theta, iter, false));
                }
            }
        }
        let converged = max_abs(&g) <= tol;
        Ok((theta, max_iter, converged))
    }
}

/// `ln(1 + eᶻ)` without overflow.
fn softplus(z: f64) -> f64 {
    z.max(0.) + (-z.abs()).exp().ln_1p()
}

/// `1 / (1 + e⁻ᶻ)` without overflow.
fn sigmoid(z: f64) -> f64 {
    if z >= 0. {
        1. / (1. + (-z).exp())
    } else {
        let e = z.exp();
        e / (1. + e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_model::testdata::uniform;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    /// Two overlapping clouds: label 1 more likely when x0 − x1 + 0.3 > 0.
    fn classification_data(n: usize, seed: u64) -> (Array2<f64>, Array1<f64>) {
        let mut next = uniform(seed);
        let x = Array2::from_shape_simple_fn((n, 3), &mut next);
        let y = x
            .rows()
            .into_iter()
            .map(|r| {
                if r[0] - r[1] + 0.3 + 0.8 * next() > 0. {
                    1.
                } else {
                    0.
                }
            })
            .collect();
        (x, y)
    }

    #[test]
    fn newton_reaches_a_stationary_point() {
        let (x, y) = classification_data(300, 21);
        let m = LogisticRegression::new()
            .tol(1e-10)
            .fit(x.view(), y.view())
            .unwrap();
        assert!(m.converged && m.n_iter < 20, "n_iter = {}", m.n_iter);
        let problem = Problem::new(x.view(), y.view(), 1., true);
        let theta = ndarray::concatenate![Axis(0), m.coef, array![m.intercept]];
        assert!(max_abs(&problem.value_grad(&theta).1) <= 1e-10);
        // Signs follow the generating rule.
        assert!(m.coef[0] > 0. && m.coef[1] < 0.);
    }

    #[test]
    fn gradient_descent_matches_newton() {
        let (x, y) = classification_data(200, 22);
        let newton = LogisticRegression::new()
            .tol(1e-12)
            .fit(x.view(), y.view())
            .unwrap();
        let gd = LogisticRegression::new()
            .solver(LogisticSolver::GradientDescent)
            .max_iter(100_000)
            .tol(1e-9)
            .fit(x.view(), y.view())
            .unwrap();
        assert!(gd.converged);
        assert_abs_diff_eq!(gd.coef, newton.coef, epsilon = 1e-6);
        assert_abs_diff_eq!(gd.intercept, newton.intercept, epsilon = 1e-6);
    }

    #[test]
    fn separable_data_stays_finite() {
        let x = array![[-2.], [-1.], [1.], [2.]];
        let y = array![0., 0., 1., 1.];
        let m = LogisticRegression::new()
            .c(1e6)
            .max_iter(1000)
            .fit(x.view(), y.view())
            .unwrap();
        assert!(m.coef[0].is_finite() && m.coef[0] > 1.);
        assert_eq!(
            m.predict(x.view()).unwrap(),
            array![false, false, true, true]
        );
        let p = m.predict_proba(x.view()).unwrap();
        assert!(p.iter().all(|&p| (0. ..=1.).contains(&p)));
    }

    #[test]
    fn without_intercept_and_strong_penalty() {
        let (x, y) = classification_data(100, 23);
        let m = LogisticRegression::new()
            .fit_intercept(false)
            .fit(x.view(), y.view())
            .unwrap();
        assert_eq!(m.intercept, 0.);
        let tiny = LogisticRegression::new()
            .c(1e-8)
            .fit(x.view(), y.view())
            .unwrap();
        assert!(max_abs(&tiny.coef) < 1e-6);
    }

    #[test]
    fn rejects_bad_labels_and_params() {
        let x = array![[1.], [2.]];
        assert!(
            LogisticRegression::new()
                .fit(x.view(), array![0., 2.].view())
                .is_err()
        );
        assert!(
            LogisticRegression::new()
                .fit(x.view(), array![1., 1.].view())
                .is_err()
        );
        assert!(
            LogisticRegression::new()
                .c(0.)
                .fit(x.view(), array![0., 1.].view())
                .is_err()
        );
    }

    #[test]
    fn stable_sigmoid_and_softplus() {
        assert_eq!(sigmoid(1000.), 1.);
        assert_eq!(sigmoid(-1000.), 0.);
        assert_abs_diff_eq!(softplus(1000.), 1000.);
        assert_abs_diff_eq!(softplus(0.), 2f64.ln());
        assert!(softplus(-1000.) >= 0.);
    }
}
