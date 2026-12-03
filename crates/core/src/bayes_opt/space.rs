//! The box to search.

use crate::KanokError;

/// One variable: its range and how to spread points over it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dimension {
    pub low: f64,
    pub high: f64,
    /// Work with the logarithm: for scales such as a learning rate.
    pub log: bool,
}

impl Dimension {
    pub fn uniform(low: f64, high: f64) -> Self {
        Self {
            low,
            high,
            log: false,
        }
    }

    pub fn log_uniform(low: f64, high: f64) -> Self {
        Self {
            low,
            high,
            log: true,
        }
    }

    pub(crate) fn check(&self) -> Result<(), KanokError> {
        let (lo, hi) = (self.low, self.high);
        if !(lo < hi && (hi - lo).is_finite()) {
            return Err(KanokError::InvalidParameter(format!(
                "bounds must be finite with low < high, got ({lo}, {hi})"
            )));
        }
        if self.log && lo <= 0. {
            return Err(KanokError::InvalidParameter(format!(
                "log-uniform bounds must be > 0, got ({lo}, {hi})"
            )));
        }
        Ok(())
    }

    pub(crate) fn contains(&self, v: f64) -> bool {
        (self.low..=self.high).contains(&v)
    }

    /// Maps the range to `[0, 1]`.
    pub(crate) fn to_unit(self, v: f64) -> f64 {
        let u = if self.log {
            (v / self.low).ln() / (self.high / self.low).ln()
        } else {
            (v - self.low) / (self.high - self.low)
        };
        u.clamp(0., 1.)
    }

    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn from_unit(self, u: f64) -> f64 {
        let v = if self.log {
            self.low * (u * (self.high / self.low).ln()).exp()
        } else {
            self.low + u * (self.high - self.low)
        };
        v.clamp(self.low, self.high)
    }
}
