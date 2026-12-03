//! t-SNE (t-distributed stochastic neighbor embedding), with scikit-learn's
//! parameters, defaults and optimizer.
//!
//! Similarities `p_ij` between rows come from Gaussians whose widths are tuned
//! so each row has about `perplexity` neighbors. Similarities `q_ij` in the map
//! come from a Student-t distribution. Gradient descent moves the map's points
//! to minimize the Kullback–Leibler divergence `Σ p_ij log(p_ij / q_ij)`.
//!
//! | Method | `p_ij` | Repulsion | Cost per step |
//! |---|---|---|---|
//! | Barnes–Hut | nearest neighbors only | [`Tree`] | `O(n log n)` |
//! | exact | all pairs | all pairs | `O(n²)` |
//!
//! One difference from scikit-learn: with 3 or more output dimensions (more
//! than one degree of freedom) this uses the true gradient of the divergence.
//! scikit-learn raises the attraction and repulsion terms to an extra power,
//! which agrees only for 1- and 2-dimensional maps.

use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;

use super::Metric;
use super::tree::{Tree, student_t};
use crate::KanokError;
use crate::decomposition::{NComponents, Pca};
use crate::neighbors::{knn, sq_dist};
use crate::rng::Rng;
use crate::validate::{check_features, check_non_negative};

/// Iterations of early exaggeration, scikit-learn's `_EXPLORATION_MAX_ITER`.
const EXPLORATION_ITER: usize = 250;
/// How often the divergence is computed and convergence checked.
const CHECK_EVERY: usize = 50;
/// Standard deviation of the first axis of the starting map.
const INIT_STD: f64 = 1e-4;

/// Where the map starts.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum TsneInit {
    /// The leading principal components, scaled to a tiny size.
    #[default]
    Pca,
    /// Gaussian noise.
    Random,
    /// The given `n × n_components` map, used as is.
    Array(Array2<f64>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TsneMethod {
    /// Approximate, for maps with at most 3 dimensions.
    #[default]
    BarnesHut,
    Exact,
}

/// t-SNE parameters (a builder).
#[derive(Debug, Clone, PartialEq)]
pub struct Tsne {
    n_components: usize,
    perplexity: f64,
    early_exaggeration: f64,
    learning_rate: Option<f64>,
    max_iter: usize,
    n_iter_without_progress: usize,
    min_grad_norm: f64,
    metric: Metric,
    init: TsneInit,
    method: TsneMethod,
    angle: f64,
    random_state: u64,
}

impl Default for Tsne {
    fn default() -> Self {
        Self {
            n_components: 2,
            perplexity: 30.,
            early_exaggeration: 12.,
            learning_rate: None,
            max_iter: 1000,
            n_iter_without_progress: 300,
            min_grad_norm: 1e-7,
            metric: Metric::Euclidean,
            init: TsneInit::Pca,
            method: TsneMethod::BarnesHut,
            angle: 0.5,
            random_state: 0,
        }
    }
}

/// A finished map.
#[derive(Debug, Clone, PartialEq)]
pub struct TsneModel {
    /// `n × n_components`.
    pub embedding: Array2<f64>,
    /// The divergence at the last iteration, as scikit-learn reports it.
    pub kl_divergence: f64,
    /// Index of the last iteration (from 0, like scikit-learn's `n_iter_`).
    pub n_iter: usize,
    pub learning_rate: f64,
}

impl Tsne {
    pub fn new() -> Self {
        Self::default()
    }

    /// Dimensions of the map (default 2).
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    /// Roughly how many neighbors each row has (default 30). Must be below `n`.
    pub fn perplexity(mut self, perplexity: f64) -> Self {
        self.perplexity = perplexity;
        self
    }

    /// Factor on the similarities during the first 250 iterations (default 12).
    pub fn early_exaggeration(mut self, factor: f64) -> Self {
        self.early_exaggeration = factor;
        self
    }

    /// Step size; `None` (default): `max(n / early_exaggeration / 4, 50)`.
    pub fn learning_rate(mut self, rate: Option<f64>) -> Self {
        self.learning_rate = rate;
        self
    }

    /// Total iterations, at least 250 (default 1000).
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }

    /// Stop after this many iterations without a lower divergence (default 300).
    pub fn n_iter_without_progress(mut self, n: usize) -> Self {
        self.n_iter_without_progress = n;
        self
    }

    /// Stop when the gradient norm falls to this (default 1e-7).
    pub fn min_grad_norm(mut self, norm: f64) -> Self {
        self.min_grad_norm = norm;
        self
    }

    pub fn metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }

    pub fn init(mut self, init: TsneInit) -> Self {
        self.init = init;
        self
    }

    pub fn method(mut self, method: TsneMethod) -> Self {
        self.method = method;
        self
    }

    /// Barnes–Hut accuracy in `[0, 1]`: smaller is more exact and slower (default 0.5).
    pub fn angle(mut self, angle: f64) -> Self {
        self.angle = angle;
        self
    }

    /// Seed for the random start and the randomized PCA solver.
    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    fn check(&self, x: ArrayView2<f64>) -> Result<(), KanokError> {
        let (n, d) = x.dim();
        if n < 2 || d == 0 {
            return Err(KanokError::InvalidInput(format!(
                "t-SNE needs at least 2 samples and 1 feature, got shape {:?}",
                x.dim()
            )));
        }
        check_features(x, d)?;
        let invalid = |msg: String| Err(KanokError::InvalidParameter(msg));
        if self.n_components == 0 {
            return invalid("n_components must be >= 1".into());
        }
        if self.method == TsneMethod::BarnesHut && self.n_components > 3 {
            return invalid(
                "the Barnes-Hut method supports n_components <= 3; use the exact method".into(),
            );
        }
        if !(self.perplexity.is_finite() && self.perplexity > 0.) {
            return invalid(format!("perplexity must be > 0, got {}", self.perplexity));
        }
        if self.perplexity >= n as f64 {
            return invalid(format!(
                "perplexity ({}) must be less than n_samples ({n})",
                self.perplexity
            ));
        }
        if !(self.early_exaggeration.is_finite() && self.early_exaggeration >= 1.) {
            return invalid(format!(
                "early_exaggeration must be >= 1, got {}",
                self.early_exaggeration
            ));
        }
        if let Some(rate) = self.learning_rate
            && !(rate.is_finite() && rate > 0.)
        {
            return invalid(format!("learning_rate must be > 0, got {rate}"));
        }
        if self.max_iter < EXPLORATION_ITER {
            return invalid(format!(
                "max_iter must be >= {EXPLORATION_ITER}, got {}",
                self.max_iter
            ));
        }
        check_non_negative("min_grad_norm", self.min_grad_norm)?;
        if !(0. ..=1.).contains(&self.angle) {
            return invalid(format!("angle must be in [0, 1], got {}", self.angle));
        }
        if let TsneInit::Array(y) = &self.init {
            if y.dim() != (n, self.n_components) {
                return Err(KanokError::InvalidInput(format!(
                    "init has shape {:?}, expected ({n}, {})",
                    y.dim(),
                    self.n_components
                )));
            }
            check_features(y.view(), self.n_components)?;
        }
        Ok(())
    }

    /// Maps the rows of `x`.
    pub fn fit(&self, x: ArrayView2<f64>) -> Result<TsneModel, KanokError> {
        self.check(x)?;
        let n = x.nrows();
        let start = self.start(x)?;
        // Cosine distance is half the squared Euclidean distance of unit vectors.
        let unit = match self.metric {
            Metric::Euclidean => None,
            Metric::Cosine => Some(unit_rows(x)?),
        };
        let x = unit.as_ref().map_or(x, |u| u.view());

        let rate = self
            .learning_rate
            .unwrap_or_else(|| (n as f64 / self.early_exaggeration / 4.).max(50.));
        let dof = self.dof();
        let (y, kl, n_iter) = match self.method {
            TsneMethod::Exact => {
                let mut p = joint_dense(x, self.perplexity, self.metric);
                let k = self.n_components;
                self.optimize(start, rate, |y, grad, scale, error| {
                    if let Some(scale) = scale {
                        p.iter_mut().for_each(|p| *p *= scale);
                    }
                    exact_gradient(&p, y, k, dof, grad, error)
                })
            }
            TsneMethod::BarnesHut => {
                let mut p = joint_sparse(x, self.n_neighbors(n), self.perplexity, self.metric);
                let angle = self.angle;
                let gradient = match self.n_components {
                    1 => barnes_hut_gradient::<1>,
                    2 => barnes_hut_gradient::<2>,
                    _ => barnes_hut_gradient::<3>,
                };
                self.optimize(start, rate, |y, grad, scale, error| {
                    if let Some(scale) = scale {
                        p.values.iter_mut().for_each(|p| *p *= scale);
                    }
                    gradient(&p, y, angle, dof, grad, error)
                })
            }
        };
        let embedding = Array2::from_shape_vec((n, self.n_components), y).expect("n × k values");
        if !embedding.iter().all(|v| v.is_finite()) {
            return Err(KanokError::Numerical(
                "the t-SNE map diverged; try a smaller learning_rate".into(),
            ));
        }
        Ok(TsneModel {
            embedding,
            kl_divergence: kl,
            n_iter,
            learning_rate: rate,
        })
    }

    /// The divergence at the map `y` (without exaggeration) and its gradient:
    /// what [`Self::fit`] minimizes.
    pub fn objective(
        &self,
        x: ArrayView2<f64>,
        y: ArrayView2<f64>,
    ) -> Result<(f64, Array2<f64>), KanokError> {
        let y = y.as_standard_layout().into_owned();
        let k = self.n_components;
        let at = Self {
            init: TsneInit::Array(y.clone()),
            ..self.clone()
        };
        at.check(x)?;
        let unit = match self.metric {
            Metric::Euclidean => None,
            Metric::Cosine => Some(unit_rows(x)?),
        };
        let x = unit.as_ref().map_or(x, |u| u.view());
        let y = y.into_raw_vec_and_offset().0;
        let mut grad = vec![0.; y.len()];
        let kl = match self.method {
            TsneMethod::Exact => {
                let p = joint_dense(x, self.perplexity, self.metric);
                exact_gradient(&p, &y, k, self.dof(), &mut grad, true)
            }
            TsneMethod::BarnesHut => {
                let p = joint_sparse(x, self.n_neighbors(x.nrows()), self.perplexity, self.metric);
                let run = match k {
                    1 => barnes_hut_gradient::<1>,
                    2 => barnes_hut_gradient::<2>,
                    _ => barnes_hut_gradient::<3>,
                };
                run(&p, &y, self.angle, self.dof(), &mut grad, true)
            }
        };
        let grad = Array2::from_shape_vec((x.nrows(), k), grad).expect("n × k values");
        Ok((kl, grad))
    }

    /// Degrees of freedom of the map's Student-t distribution.
    fn dof(&self) -> f64 {
        self.n_components.saturating_sub(1).max(1) as f64
    }

    /// Neighbors per row that the Barnes–Hut method keeps.
    fn n_neighbors(&self, n: usize) -> usize {
        (n - 1).min((3. * self.perplexity + 1.) as usize)
    }

    /// The starting map, row-major.
    fn start(&self, x: ArrayView2<f64>) -> Result<Vec<f64>, KanokError> {
        let (n, k) = (x.nrows(), self.n_components);
        let start = match &self.init {
            TsneInit::Array(y) => y.as_standard_layout().into_owned(),
            TsneInit::Random => {
                let mut rng = Rng::new(self.random_state);
                Array2::from_shape_simple_fn((n, k), || INIT_STD * rng.normal())
            }
            TsneInit::Pca => {
                let pca = Pca::new(NComponents::Count(k))
                    .random_state(self.random_state)
                    .fit(x)?;
                let mut y = pca.transform(x)?;
                let std = y.column(0).std(0.);
                // Constant data has no principal direction: everything stays at 0.
                if std > 0. {
                    y.mapv_inplace(|v| v / std * INIT_STD);
                }
                y
            }
        };
        Ok(start.as_standard_layout().iter().copied().collect())
    }

    /// Early exaggeration, then the main run. `objective(y, grad, scale, error)`
    /// first multiplies the similarities by `scale` if given, then writes the
    /// gradient and returns the divergence if `error` is set.
    fn optimize(
        &self,
        mut y: Vec<f64>,
        rate: f64,
        mut objective: impl FnMut(&[f64], &mut [f64], Option<f64>, bool) -> f64,
    ) -> (Vec<f64>, f64, usize) {
        let mut scale = Some(self.early_exaggeration);
        let first = Descent {
            from: 0,
            to: EXPLORATION_ITER,
            momentum: 0.5,
            patience: EXPLORATION_ITER,
            rate,
            min_grad_norm: self.min_grad_norm,
        };
        let (mut kl, mut it) = first.run(&mut y, |y, g, e| objective(y, g, scale.take(), e));
        if it + 1 < self.max_iter {
            scale = Some(1. / self.early_exaggeration);
            let second = Descent {
                from: it + 1,
                to: self.max_iter,
                momentum: 0.8,
                patience: self.n_iter_without_progress,
                ..first
            };
            (kl, it) = second.run(&mut y, |y, g, e| objective(y, g, scale.take(), e));
        }
        (y, kl, it)
    }
}

/// Gradient descent with momentum and a per-coordinate gain (Jacobs's
/// delta-bar-delta), as in scikit-learn's `_gradient_descent`.
#[derive(Debug, Clone, Copy)]
struct Descent {
    from: usize,
    to: usize,
    momentum: f64,
    patience: usize,
    rate: f64,
    min_grad_norm: f64,
}

impl Descent {
    /// Returns the last divergence computed and the last iteration's index.
    fn run(
        &self,
        y: &mut [f64],
        mut objective: impl FnMut(&[f64], &mut [f64], bool) -> f64,
    ) -> (f64, usize) {
        let mut update = vec![0.; y.len()];
        let mut gains = vec![1.; y.len()];
        let mut grad = vec![0.; y.len()];
        let (mut error, mut best, mut best_iter) = (f64::MAX, f64::MAX, self.from);
        let mut last = self.from;
        for i in self.from..self.to {
            last = i;
            let check = (i + 1) % CHECK_EVERY == 0;
            let value = objective(y, &mut grad, check || i + 1 == self.to);
            for (((y, u), gain), g) in y.iter_mut().zip(&mut update).zip(&mut gains).zip(&mut grad)
            {
                let next = if *u * *g < 0. {
                    *gain + 0.2
                } else {
                    *gain * 0.8
                };
                *gain = f64::max(next, 0.01);
                *g *= *gain;
                *u = self.momentum * *u - self.rate * *g;
                *y += *u;
            }
            if check || i + 1 == self.to {
                error = value;
            }
            if check {
                if error < best {
                    best = error;
                    best_iter = i;
                } else if i - best_iter > self.patience {
                    break;
                }
                if grad.iter().map(|g| g * g).sum::<f64>().sqrt() <= self.min_grad_norm {
                    break;
                }
            }
        }
        (error, last)
    }
}

/// Rows scaled to unit length.
pub(super) fn unit_rows(x: ArrayView2<f64>) -> Result<Array2<f64>, KanokError> {
    let mut u = x.to_owned();
    for (i, mut row) in u.rows_mut().into_iter().enumerate() {
        let norm = row.dot(&row).sqrt();
        if norm == 0. {
            return Err(KanokError::InvalidInput(format!(
                "row {i} is all zeros, which has no cosine distance"
            )));
        }
        row /= norm;
    }
    Ok(u)
}

/// The squared distance the Gaussians use, from a squared Euclidean one.
fn sq_distance(metric: Metric, sq_euclidean: f64) -> f64 {
    match metric {
        Metric::Euclidean => sq_euclidean,
        Metric::Cosine => (sq_euclidean / 2.).powi(2),
    }
}

/// Fills `p` with the conditional probabilities `p_{j|i} ∝ exp(−β d²_ij)` for
/// the `β` whose entropy is `log(perplexity)`, by bisection.
pub(super) fn conditional(sq_dists: &[f64], perplexity: f64, p: &mut [f64]) {
    let target = perplexity.ln();
    let (mut lo, mut hi, mut beta) = (f64::NEG_INFINITY, f64::INFINITY, 1.);
    // Shifting all distances leaves the probabilities alone and keeps the
    // largest exponential at 1, so the sum can't underflow.
    let nearest = sq_dists.iter().copied().fold(f64::INFINITY, f64::min);
    for _ in 0..100 {
        let mut sum = 0.;
        for (p, d) in p.iter_mut().zip(sq_dists) {
            *p = (-(d - nearest) * beta).exp();
            sum += *p;
        }
        let mut mean = 0.;
        for (p, d) in p.iter_mut().zip(sq_dists) {
            *p /= sum;
            mean += (d - nearest) * *p;
        }
        let diff = sum.ln() + beta * mean - target;
        if diff.abs() <= 1e-5 {
            break;
        }
        if diff > 0. {
            lo = beta;
            beta = if hi == f64::INFINITY {
                beta * 2.
            } else {
                (beta + hi) / 2.
            };
        } else {
            hi = beta;
            beta = if lo == f64::NEG_INFINITY {
                beta / 2.
            } else {
                (beta + lo) / 2.
            };
        }
    }
}

/// A symmetric sparse matrix in compressed rows, columns ascending.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Sparse {
    pub starts: Vec<usize>,
    pub columns: Vec<u32>,
    pub values: Vec<f64>,
}

/// Joint probabilities over each row's `k` nearest neighbors, summing to 1.
pub(super) fn joint_sparse(
    x: ArrayView2<f64>,
    k: usize,
    perplexity: f64,
    metric: Metric,
) -> Sparse {
    let n = x.nrows();
    let nn = knn(x, k);
    let mut cond = vec![0.; n * k];
    cond.par_chunks_mut(k).enumerate().for_each(|(i, p)| {
        let d: Vec<f64> = nn
            .row(i)
            .1
            .iter()
            .map(|&d| sq_distance(metric, d))
            .collect();
        conditional(&d, perplexity, p);
    });
    // p_ij = (p_{j|i} + p_{i|j}) / total: each entry goes to its row and, mirrored, to its column.
    let mut rows: Vec<Vec<(u32, f64)>> = vec![Vec::with_capacity(2 * k); n];
    for i in 0..n {
        for (&j, &p) in nn.row(i).0.iter().zip(&cond[i * k..(i + 1) * k]) {
            rows[i].push((j, p));
            rows[j as usize].push((i as u32, p));
        }
    }
    rows.par_iter_mut().for_each(|row| {
        row.sort_unstable_by_key(|e| e.0);
        row.dedup_by(|next, kept| {
            let same = next.0 == kept.0;
            if same {
                kept.1 += next.1;
            }
            same
        });
    });
    let total: f64 = rows.iter().flatten().map(|e| e.1).sum();
    let total = total.max(f64::EPSILON);
    let mut out = Sparse {
        starts: vec![0],
        columns: Vec::new(),
        values: Vec::new(),
    };
    for row in rows {
        for (j, p) in row {
            out.columns.push(j);
            out.values.push(p / total);
        }
        out.starts.push(out.columns.len());
    }
    out
}

/// Joint probabilities of all pairs, `n × n` with a zero diagonal.
pub(super) fn joint_dense(x: ArrayView2<f64>, perplexity: f64, metric: Metric) -> Vec<f64> {
    let n = x.nrows();
    let mut cond = vec![0.; n * n];
    cond.par_chunks_mut(n).enumerate().for_each(|(i, out)| {
        let xi = x.row(i);
        let d: Vec<f64> = x
            .axis_iter(Axis(0))
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, xj)| sq_distance(metric, sq_dist(xi, xj)))
            .collect();
        let mut p = vec![0.; n - 1];
        conditional(&d, perplexity, &mut p);
        out[..i].copy_from_slice(&p[..i]);
        out[i + 1..].copy_from_slice(&p[i..]);
    });
    let total = (2. * cond.iter().sum::<f64>()).max(f64::EPSILON);
    let mut joint = vec![0.; n * n];
    joint.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
        for (j, p) in row.iter_mut().enumerate() {
            if i != j {
                *p = ((cond[i * n + j] + cond[j * n + i]) / total).max(f64::EPSILON);
            }
        }
    });
    joint
}

/// `4` for one degree of freedom: the factor in front of the gradient.
fn gradient_factor(dof: f64) -> f64 {
    2. * (dof + 1.) / dof
}

/// Gradient of the divergence over all pairs; `k` is the map's dimension.
pub(super) fn exact_gradient(
    p: &[f64],
    y: &[f64],
    k: usize,
    dof: f64,
    grad: &mut [f64],
    error: bool,
) -> f64 {
    let n = y.len() / k;
    let sq = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum() };
    // Per-row sums, added in order: the same result on any number of threads.
    let shares: Vec<f64> = y
        .par_chunks(k)
        .enumerate()
        .map(|(i, yi)| {
            let all: f64 = y.chunks(k).map(|yj| student_t(sq(yi, yj), dof).1).sum();
            debug_assert!(i < n);
            all - 1. // the point itself
        })
        .collect();
    let z = shares.iter().sum::<f64>().max(f64::EPSILON);
    let c = gradient_factor(dof);
    let errors: Vec<f64> = grad
        .par_chunks_mut(k)
        .enumerate()
        .map(|(i, g)| {
            let yi = &y[i * k..(i + 1) * k];
            g.fill(0.);
            let mut kl = 0.;
            for (j, (yj, &pij)) in y.chunks(k).zip(&p[i * n..(i + 1) * n]).enumerate() {
                if i == j {
                    continue;
                }
                let (b, w) = student_t(sq(yi, yj), dof);
                let q = (w / z).max(f64::EPSILON);
                let f = c * (pij - q) * b;
                for (g, (a, b)) in g.iter_mut().zip(yi.iter().zip(yj)) {
                    *g += f * (a - b);
                }
                if error {
                    kl += pij * (pij / q).ln();
                }
            }
            kl
        })
        .collect();
    errors.iter().sum()
}

/// Gradient with sparse similarities and tree-approximated repulsion.
pub(super) fn barnes_hut_gradient<const D: usize>(
    p: &Sparse,
    y: &[f64],
    angle: f64,
    dof: f64,
    grad: &mut [f64],
    error: bool,
) -> f64 {
    let points = y.as_chunks::<D>().0;
    let repulsion = Tree::new(points).repulsion(angle, dof);
    let z = repulsion
        .iter()
        .map(|r| r.weight)
        .sum::<f64>()
        .max(f64::EPSILON);
    let c = gradient_factor(dof);
    let errors: Vec<f64> = grad
        .par_chunks_mut(D)
        .enumerate()
        .with_min_len(128)
        .map(|(i, g)| {
            let yi = &points[i];
            let mut pull = [0.; D];
            let mut kl = 0.;
            let range = p.starts[i]..p.starts[i + 1];
            for (&j, &pij) in p.columns[range.clone()].iter().zip(&p.values[range]) {
                let yj = &points[j as usize];
                let diff: [f64; D] = std::array::from_fn(|a| yi[a] - yj[a]);
                let (b, w) = student_t(diff.iter().map(|d| d * d).sum(), dof);
                for a in 0..D {
                    pull[a] += pij * b * diff[a];
                }
                if error {
                    let tiny = f64::from(f32::MIN_POSITIVE);
                    kl += pij * (pij.max(tiny) / (w / z).max(tiny)).ln();
                }
            }
            for a in 0..D {
                g[a] = c * (pull[a] - repulsion[i].force[a] / z);
            }
            kl
        })
        .collect();
    errors.iter().sum()
}
