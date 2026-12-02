//! ε-support vector regression.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::Kernel;
use super::rows::kernel_sums;
use super::smo::{Problem, solve};
use super::svc::{SvmParams, svm_setters};
use crate::KanokError;
use crate::linalg::standard;
use crate::validate::{check_features, check_non_negative, check_sample_weight, check_xy};

/// Support vector regression: errors up to `ε` cost nothing, larger ones cost
/// `C` per unit (scikit-learn's `SVR`).
///
/// Each sample has two coefficients over the same kernel row: one in `[0, C]`
/// pushing the function up and one in `[−C, 0]` pushing it down, with linear
/// terms `ε − y` and `−ε − y`. The solver is the one behind [`super::Svc`].
#[derive(Debug, Clone, PartialEq)]
pub struct Svr {
    params: SvmParams,
    epsilon: f64,
}

impl Default for Svr {
    fn default() -> Self {
        Self {
            params: SvmParams::default(),
            epsilon: 0.1,
        }
    }
}

impl Svr {
    pub fn new() -> Self {
        Self::default()
    }

    svm_setters!();

    /// Half-width of the error-free tube, `>= 0` (default 0.1).
    pub fn epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    pub fn fit(&self, x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<SvrModel, KanokError> {
        self.fit_weighted(x, y, None)
    }

    /// `sample_weight` scales each sample's `C`; zero drops the sample.
    pub fn fit_weighted(
        &self,
        x: ArrayView2<f64>,
        y: ArrayView1<f64>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<SvrModel, KanokError> {
        self.params.check()?;
        check_non_negative("epsilon", self.epsilon)?;
        check_xy(x, y)?;
        if let Some(w) = sample_weight {
            check_sample_weight(w, x.nrows())?;
        }
        let weight = |i: usize| sample_weight.map_or(1., |w| w[i]);
        let idx: Vec<usize> = (0..x.nrows()).filter(|&i| weight(i) > 0.).collect();
        let n = idx.len();
        let c: Vec<f64> = idx.iter().map(|&i| self.params.c * weight(i)).collect();
        let xs = x.select(Axis(0), &idx);
        let up = idx.iter().map(|&i| self.epsilon - y[i]);
        let down = idx.iter().map(|&i| -self.epsilon - y[i]);
        let problem = Problem {
            x: standard(xs.view()).iter().copied().collect(),
            d: x.ncols(),
            q: up.chain(down).collect(),
            lo: vec![0.; n]
                .into_iter()
                .chain(c.iter().map(|c| -c))
                .collect(),
            hi: c.iter().copied().chain(vec![0.; n]).collect(),
        };
        let s = solve(&problem, &self.params.solver)?;
        let coef: Vec<f64> = (0..n).map(|t| s.beta[t] + s.beta[n + t]).collect();
        let support: Vec<usize> = (0..n).filter(|&t| coef[t] != 0.).collect();
        Ok(SvrModel {
            support_vectors: xs.select(Axis(0), &support),
            dual_coef: support.iter().map(|&t| coef[t]).collect(),
            support: support.into_iter().map(|t| idx[t]).collect(),
            intercept: -s.rho,
            n_iter: s.n_iter,
            converged: s.converged,
            kernel: self.params.solver.kernel,
        })
    }
}

/// A fitted support vector regression: `f(x) = Σ dual_coefᵢ K(xᵢ, x) + intercept`.
#[derive(Debug, Clone, PartialEq)]
pub struct SvrModel {
    /// Training rows that are support vectors.
    pub support: Vec<usize>,
    pub support_vectors: Array2<f64>,
    pub dual_coef: Array1<f64>,
    pub intercept: f64,
    pub n_iter: usize,
    pub converged: bool,
    pub kernel: Kernel,
}

impl SvrModel {
    pub fn n_features(&self) -> usize {
        self.support_vectors.ncols()
    }

    pub fn predict(&self, x: ArrayView2<f64>) -> Result<Array1<f64>, KanokError> {
        check_features(x, self.n_features())?;
        let sums = kernel_sums(
            self.kernel,
            self.n_features(),
            standard(x).as_slice().expect("standard layout"),
            standard(self.support_vectors.view())
                .as_slice()
                .expect("standard layout"),
            self.dual_coef.as_slice().expect("contiguous"),
        )?;
        Ok(Array1::from(sums) + self.intercept)
    }
}
