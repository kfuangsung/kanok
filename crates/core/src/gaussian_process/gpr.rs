//! Fitting and prediction.

use std::borrow::Cow;

use faer::Par;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

use super::Kernel;
use crate::KanokError;
use crate::linalg::{Cholesky, standard};
use crate::optim::{BoundedOptions, minimize_bounded};
use crate::rng::Rng;
use crate::validate::{check_features, check_non_negative, check_xy};

/// Rows handled together when predicting.
const CHUNK: usize = 64;
/// Kernel matrices smaller than this are filled on one thread.
const PAR_MIN: usize = 128;

/// Kernel hyperparameters: `k(a, b) = variance · kernel(‖(a − b)/ℓ‖)`, plus
/// `noise` on the diagonal.
#[derive(Debug, Clone, PartialEq)]
pub struct Hyperparameters {
    pub variance: f64,
    /// One length scale for all features, or one per feature.
    pub length_scale: Vec<f64>,
    pub noise: f64,
}

/// What fitting may do to a hyperparameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Bounds {
    /// Keep its value.
    Fixed,
    /// Choose it between these two positive values.
    Range(f64, f64),
}

impl Bounds {
    fn check(self, name: &str) -> Result<(), KanokError> {
        match self {
            Self::Range(lo, hi) if !(lo > 0. && lo <= hi && hi.is_finite()) => {
                Err(KanokError::InvalidParameter(format!(
                    "{name} bounds must satisfy 0 < low <= high < inf, got ({lo}, {hi})"
                )))
            }
            _ => Ok(()),
        }
    }

    fn log(self) -> Option<(f64, f64)> {
        match self {
            Self::Fixed => None,
            Self::Range(lo, hi) => Some((lo.ln(), hi.ln())),
        }
    }
}

/// Gaussian process regression with a [`Kernel`] (see the [module docs](super)).
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianProcessRegressor {
    kernel: Kernel,
    start: Hyperparameters,
    ard: bool,
    variance_bounds: Bounds,
    length_scale_bounds: Bounds,
    noise_bounds: Bounds,
    alpha: f64,
    optimize: bool,
    n_restarts: usize,
    normalize_y: bool,
    random_state: u64,
}

impl GaussianProcessRegressor {
    pub fn new(kernel: Kernel) -> Self {
        let wide = Bounds::Range(1e-5, 1e5);
        Self {
            kernel,
            start: Hyperparameters {
                variance: 1.,
                length_scale: vec![1.],
                noise: 0.,
            },
            ard: false,
            variance_bounds: wide,
            length_scale_bounds: wide,
            noise_bounds: wide,
            alpha: 1e-10,
            optimize: true,
            n_restarts: 0,
            normalize_y: false,
            random_state: 0,
        }
    }

    /// Starting hyperparameters, or the ones to use when not optimizing
    /// (default: variance 1, length scale 1, no noise). Zero noise stays zero.
    /// One length scale per feature means they are fitted separately.
    pub fn hyperparameters(mut self, start: Hyperparameters) -> Self {
        self.start = start;
        self
    }

    /// Fits one length scale per feature (automatic relevance determination).
    pub fn ard(mut self, ard: bool) -> Self {
        self.ard = ard;
        self
    }

    /// Default `(1e-5, 1e5)`.
    pub fn variance_bounds(mut self, bounds: Bounds) -> Self {
        self.variance_bounds = bounds;
        self
    }

    /// Default `(1e-5, 1e5)`.
    pub fn length_scale_bounds(mut self, bounds: Bounds) -> Self {
        self.length_scale_bounds = bounds;
        self
    }

    /// Default `(1e-5, 1e5)`; ignored when the starting noise is 0.
    pub fn noise_bounds(mut self, bounds: Bounds) -> Self {
        self.noise_bounds = bounds;
        self
    }

    /// Added to the diagonal for numerical stability, `>= 0` (default 1e-10).
    /// Unlike the noise, it is not part of predicted variances.
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Whether to choose the hyperparameters by maximizing the marginal
    /// likelihood (default) or keep the starting ones.
    pub fn optimize(mut self, optimize: bool) -> Self {
        self.optimize = optimize;
        self
    }

    /// Extra optimizer runs from random starting points, log-uniform within
    /// the bounds (default 0). The likelihood can have several local maxima.
    pub fn n_restarts(mut self, n_restarts: usize) -> Self {
        self.n_restarts = n_restarts;
        self
    }

    /// Subtracts the mean of `y` and divides by its standard deviation before
    /// fitting (default false). Hyperparameters are then on that scale.
    pub fn normalize_y(mut self, normalize_y: bool) -> Self {
        self.normalize_y = normalize_y;
        self
    }

    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    fn check(&self, d: usize) -> Result<Hyperparameters, KanokError> {
        let positive = |name: &str, v: f64| {
            if v > 0. && v.is_finite() {
                Ok(())
            } else {
                Err(KanokError::InvalidParameter(format!(
                    "{name} must be a finite number > 0, got {v}"
                )))
            }
        };
        let mut start = self.start.clone();
        positive("variance", start.variance)?;
        for &l in &start.length_scale {
            positive("length_scale", l)?;
        }
        check_non_negative("noise", start.noise)?;
        check_non_negative("alpha", self.alpha)?;
        self.variance_bounds.check("variance")?;
        self.length_scale_bounds.check("length_scale")?;
        self.noise_bounds.check("noise")?;
        match start.length_scale.len() {
            1 if self.ard => start.length_scale = vec![start.length_scale[0]; d],
            1 => {}
            n if n == d => {}
            n => {
                return Err(KanokError::InvalidParameter(format!(
                    "length_scale has {n} entries but X has {d} features"
                )));
            }
        }
        Ok(start)
    }

    pub fn fit(&self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<GprModel, KanokError> {
        check_xy(x, y)?;
        let start = self.check(x.ncols())?;
        let (n, d) = x.dim();
        let (y_mean, y_scale) = if self.normalize_y {
            let mean = y.sum() / n as f64;
            let std = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            // Constant up to rounding: don't blow the rounding up to unit variance.
            let tiny = 10. * f64::EPSILON * mean.abs();
            (mean, if std > tiny { std } else { 1. })
        } else {
            (0., 1.)
        };
        let problem = Problem {
            kernel: self.kernel,
            x: standard(x).iter().copied().collect(),
            y: y.iter().map(|v| (v - y_mean) / y_scale).collect(),
            n,
            d,
            alpha: self.alpha,
            layout: Layout {
                variance: self.variance_bounds.log().is_some(),
                length_scale: self.length_scale_bounds.log().is_some(),
                noise: self.noise_bounds.log().is_some() && start.noise > 0.,
                template: start.clone(),
            },
        };

        let theta0 = problem.layout.pack(&start);
        let mut theta = theta0.clone();
        let (mut n_iter, mut converged) = (0, true);
        if self.optimize && !theta0.is_empty() {
            let bounds = problem.layout.bounds(
                self.variance_bounds,
                self.length_scale_bounds,
                self.noise_bounds,
            );
            let mut rng = Rng::new(self.random_state);
            let mut best: Option<crate::optim::GdResult> = None;
            for run in 0..=self.n_restarts {
                let start = if run == 0 {
                    theta0.clone()
                } else {
                    Array1::from_iter(
                        bounds
                            .iter()
                            .map(|(lo, hi)| lo + (hi - lo) * rng.next_f64()),
                    )
                };
                let res = minimize_bounded(
                    |t| {
                        let (value, grad) = problem.log_marginal_likelihood(t);
                        (-value, -grad)
                    },
                    start,
                    &bounds,
                    BoundedOptions::default(),
                );
                if best.as_ref().is_none_or(|b| res.value < b.value) {
                    best = Some(res);
                }
            }
            let best = best.expect("at least one run");
            (theta, n_iter, converged) = (best.x, best.n_iter, best.converged);
        }

        let hyperparameters = problem.layout.unpack(&theta);
        let chol = problem.factor(&hyperparameters).ok_or_else(|| {
            KanokError::Numerical(
                "the kernel matrix is not positive definite; increase alpha or the noise, \
                 or remove duplicate rows"
                    .into(),
            )
        })?;
        let mut dual = problem.y.clone();
        chol.solve(&mut dual);
        Ok(GprModel {
            log_marginal_likelihood: problem.likelihood(&chol, &dual),
            hyperparameters,
            theta,
            dual_coef: Array1::from(dual),
            y_mean,
            y_scale,
            n_iter,
            converged,
            chol,
            problem,
        })
    }
}

/// Which hyperparameters are free, i.e. entries of
/// `θ = [log variance, log ℓ…, log noise]`.
#[derive(Debug, Clone, PartialEq)]
struct Layout {
    variance: bool,
    length_scale: bool,
    noise: bool,
    template: Hyperparameters,
}

impl Layout {
    fn len(&self) -> usize {
        usize::from(self.variance)
            + usize::from(self.noise)
            + if self.length_scale {
                self.template.length_scale.len()
            } else {
                0
            }
    }

    fn pack(&self, h: &Hyperparameters) -> Array1<f64> {
        self.select(
            h.variance.ln(),
            h.length_scale.iter().map(|l| l.ln()),
            h.noise.ln(),
        )
    }

    /// The free entries of one value per hyperparameter.
    fn select<T>(&self, variance: T, length_scale: impl Iterator<Item = T>, noise: T) -> Array1<T> {
        let mut out = Vec::with_capacity(self.len());
        out.extend(self.variance.then_some(variance));
        if self.length_scale {
            out.extend(length_scale);
        }
        out.extend(self.noise.then_some(noise));
        out.into()
    }

    fn unpack(&self, theta: &Array1<f64>) -> Hyperparameters {
        let mut values = theta.iter().map(|t| t.exp());
        let mut h = self.template.clone();
        let mut next = || values.next().expect("theta has len() entries");
        if self.variance {
            h.variance = next();
        }
        if self.length_scale {
            h.length_scale.iter_mut().for_each(|l| *l = next());
        }
        if self.noise {
            h.noise = next();
        }
        h
    }

    fn bounds(&self, variance: Bounds, length_scale: Bounds, noise: Bounds) -> Vec<(f64, f64)> {
        let log = |b: Bounds| b.log().unwrap_or((0., 0.)); // fixed ones aren't selected
        let n = self.template.length_scale.len();
        self.select(
            log(variance),
            std::iter::repeat_n(log(length_scale), n),
            log(noise),
        )
        .to_vec()
    }
}

/// Training data and settings, enough to evaluate the marginal likelihood.
#[derive(Debug, Clone, PartialEq)]
struct Problem {
    kernel: Kernel,
    /// Row-major `n × d`.
    x: Vec<f64>,
    /// Normalized targets.
    y: Vec<f64>,
    n: usize,
    d: usize,
    alpha: f64,
    layout: Layout,
}

/// Rows divided by the length scales.
fn scale<'a>(x: &'a [f64], d: usize, length_scale: &[f64]) -> Cow<'a, [f64]> {
    if length_scale.iter().all(|&l| l == 1.) {
        return x.into();
    }
    let inv: Vec<f64> = (0..d)
        .map(|j| 1. / length_scale[j % length_scale.len()])
        .collect();
    x.chunks_exact(d)
        .flat_map(|row| row.iter().zip(&inv).map(|(v, s)| v * s))
        .collect()
}

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

impl Problem {
    /// Lower triangle of `K`, factored; `None` if not positive definite.
    fn factor(&self, h: &Hyperparameters) -> Option<Cholesky> {
        let (n, d) = (self.n, self.d);
        let xs = scale(&self.x, d, &h.length_scale);
        let mut k = vec![0.; n * n];
        let fill = |(j, col): (usize, &mut [f64])| {
            let xj = &xs[j * d..(j + 1) * d];
            col[j] = h.variance + h.noise + self.alpha;
            for (kij, xi) in col[j + 1..]
                .iter_mut()
                .zip(xs[(j + 1) * d..].chunks_exact(d))
            {
                *kij = h.variance * self.kernel.value(sq_dist(xi, xj));
            }
        };
        if n < PAR_MIN {
            k.chunks_exact_mut(n).enumerate().for_each(fill);
        } else {
            k.par_chunks_exact_mut(n).enumerate().for_each(fill);
        }
        Cholesky::new(k, n).ok()
    }

    /// `−½ yᵀα − ½ log det K − n/2 log 2π`.
    fn likelihood(&self, chol: &Cholesky, dual: &[f64]) -> f64 {
        let fit: f64 = self.y.iter().zip(dual).map(|(a, b)| a * b).sum();
        -0.5 * (fit + chol.log_det() + self.n as f64 * (2. * std::f64::consts::PI).ln())
    }

    /// Value and gradient at `theta`; `−∞` where `K` is not positive definite.
    fn log_marginal_likelihood(&self, theta: &Array1<f64>) -> (f64, Array1<f64>) {
        let h = self.layout.unpack(theta);
        let Some(chol) = self.factor(&h) else {
            return (f64::NEG_INFINITY, Array1::zeros(theta.len()));
        };
        let mut dual = self.y.clone();
        chol.solve(&mut dual);
        let value = self.likelihood(&chol, &dual);
        if theta.is_empty() {
            return (value, Array1::zeros(0));
        }

        // ∂/∂θ = ½ tr((ααᵀ − K⁻¹) ∂K/∂θ), one column of the symmetric matrices
        // at a time; columns are added in order, so the result doesn't depend
        // on how they were split between threads.
        let (n, d) = (self.n, self.d);
        let inv = chol.inverse_lower();
        let xs = scale(&self.x, d, &h.length_scale);
        let n_ls = h.length_scale.len();
        let column = |j: usize| {
            // [variance, noise, length scales…]
            let mut sums = vec![0.; 2 + n_ls];
            let xj = &xs[j * d..(j + 1) * d];
            let diag = 0.5 * (dual[j] * dual[j] - inv[j * n + j]);
            sums[0] = diag;
            sums[1] = diag;
            for (i, xi) in (j + 1..n).zip(xs[(j + 1) * d..].chunks_exact(d)) {
                // Both (i, j) and (j, i), hence no ½.
                let w = dual[i] * dual[j] - inv[j * n + i];
                let r2 = sq_dist(xi, xj);
                let (k, g) = self.kernel.value_and_slope(r2);
                sums[0] += w * k;
                let wg = w * g;
                if n_ls == 1 {
                    sums[2] += wg * r2;
                } else {
                    for ((s, a), b) in sums[2..].iter_mut().zip(xi).zip(xj) {
                        *s += wg * (a - b) * (a - b);
                    }
                }
            }
            sums
        };
        let columns: Vec<Vec<f64>> = if n < PAR_MIN {
            (0..n).map(column).collect()
        } else {
            (0..n).into_par_iter().map(column).collect()
        };
        let mut total = vec![0.; 2 + n_ls];
        for c in &columns {
            total.iter_mut().zip(c).for_each(|(t, v)| *t += v);
        }
        let grad = self.layout.select(
            total[0] * h.variance,
            total[2..].iter().map(|v| v * h.variance),
            total[1] * h.noise,
        );
        (value, grad)
    }
}

/// A fitted Gaussian process.
#[derive(Debug, Clone, PartialEq)]
pub struct GprModel {
    pub hyperparameters: Hyperparameters,
    /// Logarithms of the free hyperparameters: `[variance, length scales…, noise]`.
    pub theta: Array1<f64>,
    /// `K⁻¹ y` (scikit-learn's `alpha_`).
    pub dual_coef: Array1<f64>,
    /// At `theta`, for the normalized targets.
    pub log_marginal_likelihood: f64,
    /// What `normalize_y` subtracted from and divided `y` by (0 and 1 without it).
    pub y_mean: f64,
    pub y_scale: f64,
    /// Iterations of the best optimizer run.
    pub n_iter: usize,
    pub converged: bool,
    chol: Cholesky,
    problem: Problem,
}

/// Noise-free prediction at one point, with its derivatives.
#[derive(Debug, Clone, PartialEq)]
pub struct PointPrediction {
    pub mean: f64,
    pub var: f64,
    pub mean_grad: Vec<f64>,
    pub var_grad: Vec<f64>,
}

impl GprModel {
    pub fn n_features(&self) -> usize {
        self.problem.d
    }

    /// The Cholesky factor `L` of `K`.
    pub fn cholesky(&self) -> Array2<f64> {
        crate::linalg::to_array2(self.chol.l())
    }

    /// Log marginal likelihood of the training data and its gradient at other
    /// hyperparameters, given like [`GprModel::theta`].
    pub fn log_marginal_likelihood_at(
        &self,
        theta: ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), KanokError> {
        if theta.len() != self.theta.len() {
            return Err(KanokError::DimensionMismatch {
                expected: self.theta.len(),
                got: theta.len(),
            });
        }
        if !theta.iter().all(|v| v.is_finite()) {
            return Err(KanokError::InvalidInput("theta must be finite".into()));
        }
        Ok(self.problem.log_marginal_likelihood(&theta.to_owned()))
    }

    /// Calls `f` on each chunk of rows with the covariances to the training
    /// points (column-major, `n` per row of the chunk); concatenates the results.
    fn by_chunk<R, F>(&self, x: ArrayView2<f64>, f: F) -> Result<Vec<R>, KanokError>
    where
        R: Send,
        F: Fn(Vec<f64>) -> Vec<R> + Sync,
    {
        check_features(x, self.n_features())?;
        let p = &self.problem;
        let h = &self.hyperparameters;
        let xs = standard(x);
        let xs = scale(
            xs.as_slice().expect("standard layout"),
            p.d,
            &h.length_scale,
        );
        let train = scale(&p.x, p.d, &h.length_scale);
        Ok(xs
            .par_chunks(CHUNK * p.d)
            .flat_map_iter(|rows| {
                let mut k = Vec::with_capacity(rows.len() / p.d * p.n);
                for a in rows.chunks_exact(p.d) {
                    k.extend(
                        train
                            .chunks_exact(p.d)
                            .map(|b| h.variance * p.kernel.value(sq_dist(a, b))),
                    );
                }
                f(k)
            })
            .collect())
    }

    fn mean_of(&self, k: &[f64]) -> f64 {
        let m: f64 = k.iter().zip(&self.dual_coef).map(|(a, b)| a * b).sum();
        self.y_scale * m + self.y_mean
    }

    pub fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, KanokError> {
        let n = self.problem.n;
        let out = self.by_chunk(x, |k| k.chunks_exact(n).map(|c| self.mean_of(c)).collect())?;
        Ok(out.into())
    }

    /// Mean and standard deviation, of new observations (`include_noise`) or
    /// of the underlying function. Variances that round below 0 become 0.
    pub fn predict_std(
        &self,
        x: ArrayView2<f64>,
        include_noise: bool,
    ) -> Result<(Array1<f64>, Array1<f64>), KanokError> {
        let n = self.problem.n;
        let h = &self.hyperparameters;
        let prior = h.variance + if include_noise { h.noise } else { 0. };
        let out = self.by_chunk(x, |mut k| {
            let means: Vec<f64> = k.chunks_exact(n).map(|c| self.mean_of(c)).collect();
            self.chol.solve_lower(&mut k, Par::Seq);
            let vars = k
                .chunks_exact(n)
                .map(|v| prior - v.iter().map(|a| a * a).sum::<f64>());
            means
                .into_iter()
                .zip(vars.map(|v| self.y_scale * v.max(0.).sqrt()))
                .collect()
        })?;
        let (mean, std): (Vec<f64>, Vec<f64>) = out.into_iter().unzip();
        Ok((mean.into(), std.into()))
    }

    /// Mean and joint covariance of the rows of `x`.
    pub fn predict_cov(
        &self,
        x: ArrayView2<f64>,
        include_noise: bool,
    ) -> Result<(Array1<f64>, Array2<f64>), KanokError> {
        let (n, m, d) = (self.problem.n, x.nrows(), self.n_features());
        let h = &self.hyperparameters;
        let mean = self.predict(x)?;
        let v = self.by_chunk(x, |mut k| {
            self.chol.solve_lower(&mut k, Par::Seq);
            vec![k]
        })?;
        // Columns v_i = L⁻¹ k(X, x_i), as rows.
        let v = Array2::from_shape_vec((m, n), v.concat()).expect("n values per row");
        let xs = standard(x);
        let xs = scale(xs.as_slice().expect("standard layout"), d, &h.length_scale);
        let mut cov = Array2::zeros((m, m));
        let vv = v.dot(&v.t());
        for i in 0..m {
            for j in 0..=i {
                let r2 = sq_dist(&xs[i * d..(i + 1) * d], &xs[j * d..(j + 1) * d]);
                let mut c = h.variance * self.problem.kernel.value(r2) - vv[(i, j)];
                if i == j && include_noise {
                    c += h.noise;
                }
                cov[(i, j)] = c * self.y_scale * self.y_scale;
                cov[(j, i)] = cov[(i, j)];
            }
        }
        Ok((mean, cov))
    }

    /// Mean and variance of the underlying function at one point, with their
    /// gradients with respect to the point.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<PointPrediction, KanokError> {
        let p = &self.problem;
        check_features(
            ArrayView2::from_shape((1, x.len()), x).expect("one row"),
            p.d,
        )?;
        let h = &self.hyperparameters;
        let inv: Vec<f64> = (0..p.d)
            .map(|j| 1. / h.length_scale[j % h.length_scale.len()])
            .collect();
        // Covariances k and their derivative factors −v·g (times Δ_d / ℓ_d²).
        let (k, slope): (Vec<f64>, Vec<f64>) =
            p.x.chunks_exact(p.d)
                .map(|b| {
                    let r2 = x
                        .iter()
                        .zip(b)
                        .zip(&inv)
                        .map(|((a, b), s)| ((a - b) * s).powi(2))
                        .sum();
                    let (k, g) = p.kernel.value_and_slope(r2);
                    (h.variance * k, -h.variance * g)
                })
                .unzip();
        let mut w = k.clone();
        self.chol.solve_lower(&mut w, Par::Seq);
        let var = (h.variance - w.iter().map(|a| a * a).sum::<f64>()).max(0.);
        self.chol.solve_lower_transpose(&mut w, Par::Seq); // w = K⁻¹ k
        let (mut mean_grad, mut var_grad) = (vec![0.; p.d], vec![0.; p.d]);
        for (i, b) in p.x.chunks_exact(p.d).enumerate() {
            let (dm, dv) = (slope[i] * self.dual_coef[i], -2. * slope[i] * w[i]);
            for j in 0..p.d {
                let t = (x[j] - b[j]) * inv[j] * inv[j];
                mean_grad[j] += dm * t;
                var_grad[j] += dv * t;
            }
        }
        let s2 = self.y_scale * self.y_scale;
        mean_grad.iter_mut().for_each(|g| *g *= self.y_scale);
        var_grad.iter_mut().for_each(|g| *g *= s2);
        Ok(PointPrediction {
            mean: self.mean_of(&k),
            var: var * s2,
            mean_grad,
            var_grad,
        })
    }
}
