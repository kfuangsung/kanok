//! Stationary kernels: functions of the scaled distance between two points.

/// A correlation function of `r = ‖(a − b) / ℓ‖`, equal to 1 at `r = 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// `exp(−r²/2)`: infinitely smooth functions.
    Rbf,
    /// `exp(−r)`: continuous but rough functions.
    Matern12,
    /// `(1 + √3 r) exp(−√3 r)`: once differentiable functions.
    Matern32,
    /// `(1 + √5 r + 5r²/3) exp(−√5 r)`: twice differentiable functions.
    Matern52,
}

impl Kernel {
    /// `k` at squared scaled distance `r2`.
    #[inline]
    pub(crate) fn value(self, r2: f64) -> f64 {
        self.value_and_slope(r2).0
    }

    /// `(k, g)` at squared scaled distance `r2`, where `g = −k'(r)/r`. Every
    /// derivative follows from `g`, with `Δ = a − b`:
    ///
    /// ```text
    /// ∂k/∂log ℓ_d = g · (Δ_d / ℓ_d)²        ∂k/∂a_d = −g · Δ_d / ℓ_d²
    /// ```
    ///
    /// The Matérn-1/2 kernel has a kink at `r = 0`; its `g` there is 0.
    #[inline]
    pub(crate) fn value_and_slope(self, r2: f64) -> (f64, f64) {
        match self {
            Self::Rbf => {
                let k = (-0.5 * r2).exp();
                (k, k)
            }
            Self::Matern12 => {
                let r = r2.sqrt();
                let k = (-r).exp();
                (k, if r > 0. { k / r } else { 0. })
            }
            Self::Matern32 => {
                let s = (3. * r2).sqrt();
                let e = (-s).exp();
                ((1. + s) * e, 3. * e)
            }
            Self::Matern52 => {
                let s = (5. * r2).sqrt();
                let e = (-s).exp();
                ((1. + s + s * s / 3.) * e, 5. / 3. * (1. + s) * e)
            }
        }
    }
}
