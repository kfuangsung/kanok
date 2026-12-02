//! Kernel functions.

use crate::KanokError;
use crate::validate::check_non_negative;

/// A kernel `K(a, b)`, with libsvm's parameterization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kernel {
    /// `a·b`
    Linear,
    /// `(γ a·b + coef0)^degree`
    Poly { degree: u32, gamma: f64, coef0: f64 },
    /// `exp(−γ ‖a − b‖²)`
    Rbf { gamma: f64 },
    /// `tanh(γ a·b + coef0)`. Not positive semidefinite in general, so the
    /// problem may have several local optima.
    Sigmoid { gamma: f64, coef0: f64 },
}

impl Kernel {
    pub(crate) fn check(&self) -> Result<(), KanokError> {
        let (gamma, coef0) = match *self {
            Self::Linear => return Ok(()),
            Self::Rbf { gamma } => (gamma, 0.),
            Self::Poly { gamma, coef0, .. } | Self::Sigmoid { gamma, coef0 } => (gamma, coef0),
        };
        check_non_negative("gamma", gamma)?;
        if coef0.is_finite() {
            Ok(())
        } else {
            Err(KanokError::InvalidParameter(format!(
                "coef0 must be finite, got {coef0}"
            )))
        }
    }

    #[inline]
    pub(crate) fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        match *self {
            Self::Linear => dot(a, b),
            Self::Poly {
                degree,
                gamma,
                coef0,
            } => (gamma * dot(a, b) + coef0).powi(degree as i32),
            Self::Rbf { gamma } => (-gamma * sq_dist(a, b)).exp(),
            Self::Sigmoid { gamma, coef0 } => (gamma * dot(a, b) + coef0).tanh(),
        }
    }
}

/// Eight independent accumulators let LLVM vectorize the sum.
#[inline]
fn sum8(a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) -> f64 {
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let mut acc = [0f64; 8];
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += f(x[i], y[i]);
        }
    }
    let rest: f64 = ra.iter().zip(rb).map(|(&x, &y)| f(x, y)).sum();
    acc.iter().sum::<f64>() + rest
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    sum8(a, b, |x, y| x * y)
}

/// Summed directly rather than as `‖a‖² + ‖b‖² − 2a·b`, which loses precision
/// for data far from the origin.
#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    sum8(a, b, |x, y| (x - y) * (x - y))
}
