//! Acquisition functions: how promising a point is, given the prediction there.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::KanokError;
use crate::gaussian_process::PointPrediction;

/// How to trade off low predictions against uncertain ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Acquisition {
    /// Expected improvement on the lowest fitted value by more than `xi`.
    ExpectedImprovement { xi: f64 },
    /// Lower confidence bound, `mean − kappa · std`.
    LowerConfidenceBound { kappa: f64 },
}

impl Default for Acquisition {
    fn default() -> Self {
        Self::ExpectedImprovement { xi: 0. }
    }
}

/// Predictions are for unit-variance values; smaller deviations are rounding.
const MIN_STD: f64 = 1e-7;

impl Acquisition {
    pub(crate) fn check(&self) -> Result<(), KanokError> {
        match *self {
            Self::ExpectedImprovement { xi } => crate::validate::check_non_negative("xi", xi),
            Self::LowerConfidenceBound { kappa } => {
                crate::validate::check_non_negative("kappa", kappa)
            }
        }
    }

    /// The same for values divided by `scale`.
    pub(crate) fn scaled(self, scale: f64) -> Self {
        match self {
            Self::ExpectedImprovement { xi } => Self::ExpectedImprovement { xi: xi / scale },
            lcb => lcb,
        }
    }

    /// Larger is better. Expected improvement is returned as its logarithm:
    /// it has the same maximizer, but doesn't underflow to a flat 0 (with no
    /// gradient to follow) wherever improvement is unlikely.
    pub(crate) fn value(&self, mean: f64, std: f64, incumbent: f64) -> f64 {
        let std = std.max(MIN_STD);
        match *self {
            Self::ExpectedImprovement { xi } => std.ln() + log_h((incumbent - xi - mean) / std).0,
            Self::LowerConfidenceBound { kappa } => kappa * std - mean,
        }
    }

    pub(crate) fn value_and_gradient(
        &self,
        at: &PointPrediction,
        incumbent: f64,
    ) -> (f64, Vec<f64>) {
        let std = at.var.sqrt().max(MIN_STD);
        let std_slope = if at.var.sqrt() > MIN_STD {
            0.5 / std
        } else {
            0.
        };
        let (value, d_mean, d_std) = match *self {
            Self::ExpectedImprovement { xi } => {
                // log EI = log σ + log h(z), z = (incumbent − ξ − μ)/σ
                let z = (incumbent - xi - at.mean) / std;
                let (log_h, ratio) = log_h(z);
                (std.ln() + log_h, -ratio / std, (1. - ratio * z) / std)
            }
            Self::LowerConfidenceBound { kappa } => (kappa * std - at.mean, -1., kappa),
        };
        let grad = at
            .mean_grad
            .iter()
            .zip(&at.var_grad)
            .map(|(m, v)| d_mean * m + d_std * std_slope * v)
            .collect();
        (value, grad)
    }
}

/// `log h(z)` and `h'(z)/h(z)` for `h(z) = φ(z) + z Φ(z)`, whose derivative is
/// `Φ(z)`. Accurate for every `z`, where `h` itself underflows below −38.
pub(crate) fn log_h(z: f64) -> (f64, f64) {
    let log_phi = -0.5 * z * z - 0.5 * (2. * PI).ln();
    if z > -1. {
        let cdf = 0.5 * libm::erfc(-z * FRAC_1_SQRT_2);
        let h = log_phi.exp() + z * cdf;
        return (h.ln(), cdf / h);
    }
    // h = φ (1 − t R) with t = −z and the Mills ratio R(t) = Φ(−t)/φ(t).
    let t = -z;
    let (one_minus_tr, r) = if t < 25. {
        let x = t * FRAC_1_SQRT_2;
        let r = (0.5 * PI).sqrt() * (x * x).exp() * libm::erfc(x);
        (1. - t * r, r)
    } else {
        // 1 − tR = t⁻² − 3t⁻⁴ + 15t⁻⁶ − 105t⁻⁸ + …; the difference above would
        // cancel most of its digits.
        let s = 1. / (t * t);
        let series = s * (1. - s * (3. - s * (15. - s * (105. - s * (945. - s * 10395.)))));
        (series, (1. - series) / t)
    };
    (log_phi + one_minus_tr.ln(), r / one_minus_tr)
}
