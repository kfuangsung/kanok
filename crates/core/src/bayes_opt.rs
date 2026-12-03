//! Bayesian optimization: minimizing a function that is expensive to evaluate.
//!
//! [`BayesOpt`] fits a Gaussian process to the values seen so far and suggests
//! the point where an [`Acquisition`] function is largest: where the model
//! predicts a low value, is uncertain, or both. The caller evaluates the
//! function there and reports back, so the evaluation can be anything.
//!
//! ```
//! use kanok_core::bayes_opt::{BayesOpt, Dimension};
//!
//! let mut opt = BayesOpt::new(vec![Dimension::uniform(-3., 3.)]).random_state(0);
//! for _ in 0..20 {
//!     let x = opt.ask()?;
//!     opt.tell(&x, (x[0] - 1.).powi(2))?;
//! }
//! let (x, y) = opt.best().unwrap();
//! assert!((x[0] - 1.).abs() < 0.01 && y < 1e-4);
//! # Ok::<(), kanok_core::KanokError>(())
//! ```

mod acquisition;
mod space;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

pub use acquisition::Acquisition;
pub use space::Dimension;

use crate::KanokError;
use crate::gaussian_process::{
    Bounds, GaussianProcessRegressor, GprModel, Hyperparameters, Kernel,
};
use crate::optim::{BoundedOptions, minimize_bounded};
use crate::rng::Rng;

/// Random candidates scored before refining the best of them.
const N_RANDOM: usize = 1000;
/// Candidates near each of the best observations.
const N_NEAR: usize = 100;
/// How many observations to look near, and how many candidates to refine.
const N_TOP: usize = 5;
/// Observations closer than this (in the unit cube) are the same point.
const SAME_POINT: f64 = 1e-6;
/// Below this noise (for unit-variance values) evaluating a point twice tells
/// nothing new.
const NO_NOISE: f64 = 1e-5;
/// Range for the estimated noise.
const NOISE_BOUNDS: (f64, f64) = (1e-8, 1.);

/// What is known about the noise of the observed values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Noise {
    /// Estimate its variance along with the other hyperparameters.
    Estimate,
    /// Its variance; 0 for a deterministic function.
    Variance(f64),
}

/// A Bayesian optimizer (see the [module docs](self)).
#[derive(Debug, Clone, PartialEq)]
pub struct BayesOpt {
    space: Vec<Dimension>,
    n_initial: usize,
    acquisition: Acquisition,
    noise: Noise,
    random_state: u64,
    /// Observed points, and the same in the unit cube.
    x: Vec<Vec<f64>>,
    unit: Vec<Vec<f64>>,
    y: Vec<f64>,
    pending: Option<Vec<f64>>,
}

impl BayesOpt {
    pub fn new(space: Vec<Dimension>) -> Self {
        Self {
            space,
            n_initial: 10,
            acquisition: Acquisition::default(),
            noise: Noise::Estimate,
            random_state: 0,
            x: vec![],
            unit: vec![],
            y: vec![],
            pending: None,
        }
    }

    /// Observations to collect before using the model (default 10). They are
    /// suggested from a Latin hypercube; points told unasked count too.
    pub fn n_initial_points(mut self, n: usize) -> Self {
        self.n_initial = n;
        self
    }

    /// Default: expected improvement.
    pub fn acquisition(mut self, acquisition: Acquisition) -> Self {
        self.acquisition = acquisition;
        self
    }

    /// Default: estimated.
    pub fn noise(mut self, noise: Noise) -> Self {
        self.noise = noise;
        self
    }

    /// Suggestions are a function of this seed and the observations so far.
    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    /// Observed points and values, in the order told.
    pub fn observations(&self) -> (&[Vec<f64>], &[f64]) {
        (&self.x, &self.y)
    }

    /// The observed point with the lowest value (the first if tied).
    pub fn best(&self) -> Option<(&[f64], f64)> {
        let i = (0..self.y.len()).min_by(|&a, &b| self.y[a].total_cmp(&self.y[b]))?;
        Some((&self.x[i], self.y[i]))
    }

    /// Checks the settings; `ask` and `tell` do so too.
    pub fn check(&self) -> Result<(), KanokError> {
        if self.space.is_empty() {
            return Err(KanokError::InvalidParameter(
                "at least one dimension is needed".into(),
            ));
        }
        self.space.iter().try_for_each(|d| d.check())?;
        if self.n_initial == 0 {
            return Err(KanokError::InvalidParameter(
                "n_initial_points must be >= 1".into(),
            ));
        }
        self.acquisition.check()?;
        if let Noise::Variance(v) = self.noise {
            crate::validate::check_non_negative("noise", v)?;
        }
        Ok(())
    }

    /// Reports the value at a point, which need not have been asked for.
    pub fn tell(&mut self, x: &[f64], y: f64) -> Result<(), KanokError> {
        self.check()?;
        if x.len() != self.space.len() {
            return Err(KanokError::DimensionMismatch {
                expected: self.space.len(),
                got: x.len(),
            });
        }
        for (d, &v) in self.space.iter().zip(x) {
            if !d.contains(v) {
                return Err(KanokError::InvalidInput(format!(
                    "{v} is outside the bounds ({}, {})",
                    d.low, d.high
                )));
            }
        }
        if !y.is_finite() {
            return Err(KanokError::InvalidInput(format!(
                "y must be finite, got {y}"
            )));
        }
        self.x.push(x.to_vec());
        let unit = self.space.iter().zip(x).map(|(d, &v)| d.to_unit(v));
        self.unit.push(unit.collect());
        self.y.push(y);
        self.pending = None;
        Ok(())
    }

    /// The next point to evaluate; the same one until the next `tell`.
    pub fn ask(&mut self) -> Result<Vec<f64>, KanokError> {
        self.check()?;
        if let Some(x) = &self.pending {
            return Ok(x.clone());
        }
        let unit = if self.y.len() < self.n_initial {
            let mut rng = Rng::new(self.random_state);
            latin_hypercube(self.n_initial, self.space.len(), &mut rng)
                .row(self.y.len())
                .to_vec()
        } else {
            self.suggest()?
        };
        let x: Vec<f64> = self
            .space
            .iter()
            .zip(&unit)
            .map(|(d, &u)| d.from_unit(u))
            .collect();
        self.pending = Some(x.clone());
        Ok(x)
    }

    /// Maximizes the acquisition function over the unit cube.
    fn suggest(&self) -> Result<Vec<f64>, KanokError> {
        let (n, d) = (self.y.len(), self.space.len());
        // One stream per number of observations, so it needn't be stored.
        let mut rng = Rng::new(self.random_state ^ (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mean = self.y.iter().sum::<f64>() / n as f64;
        let std = (self.y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        let scale = if std > 10. * f64::EPSILON * mean.abs() {
            std
        } else {
            1.
        };
        let x = Array2::from_shape_fn((n, d), |(i, j)| self.unit[i][j]);
        let y: Array1<f64> = self.y.iter().map(|v| (v - mean) / scale).collect();
        let model = self.fit(x.view(), y.view(), scale, rng.next_u64())?;

        // What to improve on: the lowest fitted value, which with noisy values
        // is not the same as the lowest observed one.
        let incumbent = model
            .predict(x.view())?
            .fold(f64::INFINITY, |m, v| m.min(*v));
        let acq = self.acquisition.scaled(scale);

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| y[a].total_cmp(&y[b]));
        let near: Vec<usize> = order.into_iter().take(N_TOP).collect();
        let m = N_RANDOM + near.len() * N_NEAR;
        let mut cand = Array2::zeros((m, d));
        for (i, mut row) in cand.rows_mut().into_iter().enumerate() {
            if i < N_RANDOM {
                row.map_inplace(|v| *v = rng.next_f64());
            } else {
                // Spread on a log scale between 0.001 and 0.1 of the range.
                let base = &self.unit[near[(i - N_RANDOM) / N_NEAR]];
                let spread = 10f64.powf(-1. - 2. * rng.next_f64());
                for (v, b) in row.iter_mut().zip(base) {
                    *v = (b + spread * rng.normal()).clamp(0., 1.);
                }
            }
        }
        let (mean, std) = model.predict_std(cand.view(), false)?;
        let mut scored: Vec<(f64, usize)> = (0..m)
            .map(|i| (acq.value(mean[i], std[i], incumbent), i))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

        let bounds = vec![(0., 1.); d];
        let opts = BoundedOptions {
            max_iter: 50,
            grad_tol: 1e-6,
            f_tol: 1e-10,
        };
        let mut refined: Vec<(f64, Vec<f64>)> = scored[..N_TOP]
            .par_iter()
            .map(|&(value, i)| {
                let start = cand.row(i).to_owned();
                let res = minimize_bounded(
                    |p| {
                        let at = model
                            .predict_with_gradient(p.as_slice().expect("contiguous"))
                            .expect("finite point of the right size");
                        let (v, g) = acq.value_and_gradient(&at, incumbent);
                        (-v, -Array1::from(g))
                    },
                    start.clone(),
                    &bounds,
                    opts,
                );
                if -res.value > value {
                    (-res.value, res.x.to_vec())
                } else {
                    (value, start.to_vec())
                }
            })
            .collect();
        refined.sort_by(|a, b| b.0.total_cmp(&a.0));

        let unrefined = scored[N_TOP..].iter().map(|&(_, i)| cand.row(i).to_vec());
        let mut points = refined.into_iter().map(|(_, p)| p).chain(unrefined);
        let skip_seen = model.hyperparameters.noise < NO_NOISE;
        Ok(points
            .find(|p| !(skip_seen && self.seen(p)))
            .expect("the random candidates are not all observed"))
    }

    fn seen(&self, p: &[f64]) -> bool {
        self.unit
            .iter()
            .any(|u| u.iter().zip(p).all(|(a, b)| (a - b).abs() < SAME_POINT))
    }

    /// Matérn 5/2 with one length scale per dimension, on unit-variance values.
    fn fit(
        &self,
        x: ArrayView2<f64>,
        y: ArrayView1<f64>,
        scale: f64,
        seed: u64,
    ) -> Result<GprModel, KanokError> {
        let (noise, noise_bounds) = match self.noise {
            Noise::Estimate => (1e-3, Bounds::Range(NOISE_BOUNDS.0, NOISE_BOUNDS.1)),
            Noise::Variance(v) => (v / (scale * scale), Bounds::Fixed),
        };
        let gp = GaussianProcessRegressor::new(Kernel::Matern52)
            .ard(true)
            .hyperparameters(Hyperparameters {
                variance: 1.,
                length_scale: vec![0.5],
                noise,
            })
            .variance_bounds(Bounds::Range(1e-2, 1e3))
            .length_scale_bounds(Bounds::Range(1e-2, 1e2))
            .noise_bounds(noise_bounds)
            .n_restarts(2)
            .random_state(seed);
        let mut alpha = 1e-10;
        loop {
            match gp.clone().alpha(alpha).fit(x, y) {
                Err(KanokError::Numerical(_)) if alpha < 1e-4 => alpha *= 10.,
                result => return result,
            }
        }
    }
}

/// `n` points in the `d`-dimensional unit cube, exactly one in each of `n`
/// equal slices of every axis.
fn latin_hypercube(n: usize, d: usize, rng: &mut Rng) -> Array2<f64> {
    let mut out = Array2::zeros((n, d));
    for mut col in out.columns_mut() {
        let mut slices: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            slices.swap(i, rng.below(i + 1));
        }
        for (v, s) in col.iter_mut().zip(slices) {
            *v = (s as f64 + rng.next_f64()) / n as f64;
        }
    }
    out
}

#[cfg(test)]
mod tests;
