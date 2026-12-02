//! Input checks shared by the models.
//!
//! The linear models take `f64` features and the trees take `f32` (like
//! scikit-learn), so the checks are generic over the [`Real`] element type.

use ndarray::{ArrayView1, ArrayView2};

use crate::KanokError;

/// A float element type: `f32` or `f64`.
pub(crate) trait Real: Copy {
    fn finite(self) -> bool;
}

impl Real for f32 {
    fn finite(self) -> bool {
        self.is_finite()
    }
}

impl Real for f64 {
    fn finite(self) -> bool {
        self.is_finite()
    }
}

/// Checks `x` (`n × d`) and `y` (`n`): matching lengths, non-empty, all finite.
pub(crate) fn check_xy<T: Real>(x: ArrayView2<T>, y: ArrayView1<f64>) -> Result<(), KanokError> {
    if x.nrows() == 0 {
        return Err(KanokError::InvalidInput("X has no samples".into()));
    }
    if x.ncols() == 0 {
        return Err(KanokError::InvalidInput("X has no features".into()));
    }
    if x.nrows() != y.len() {
        return Err(KanokError::InvalidInput(format!(
            "X has {} samples but y has {}",
            x.nrows(),
            y.len()
        )));
    }
    if !(x.iter().all(|v| v.finite()) && y.iter().all(|v| v.is_finite())) {
        return Err(KanokError::InvalidInput(
            "X and y must not contain NaN or infinity".into(),
        ));
    }
    Ok(())
}

/// Checks that `x` has the `d` features a model was fitted on, and is finite.
pub(crate) fn check_features<T: Real>(x: ArrayView2<T>, d: usize) -> Result<(), KanokError> {
    if x.ncols() != d {
        return Err(KanokError::DimensionMismatch {
            expected: d,
            got: x.ncols(),
        });
    }
    if !x.iter().all(|v| v.finite()) {
        return Err(KanokError::InvalidInput(
            "X must not contain NaN or infinity".into(),
        ));
    }
    Ok(())
}

/// Checks per-sample weights: one per sample, finite, `>= 0`, positive total.
pub(crate) fn check_sample_weight(w: ArrayView1<f64>, n: usize) -> Result<(), KanokError> {
    if w.len() != n {
        return Err(KanokError::InvalidInput(format!(
            "sample_weight has {} entries but X has {n} samples",
            w.len()
        )));
    }
    if !w.iter().all(|v| v.is_finite() && *v >= 0.) {
        return Err(KanokError::InvalidInput(
            "sample_weight must be finite and >= 0".into(),
        ));
    }
    if w.sum() <= 0. {
        return Err(KanokError::InvalidInput(
            "sample_weight must have a positive sum".into(),
        ));
    }
    Ok(())
}

pub(crate) fn check_non_negative(name: &str, value: f64) -> Result<(), KanokError> {
    if value >= 0. && value.is_finite() {
        Ok(())
    } else {
        Err(KanokError::InvalidParameter(format!(
            "{name} must be a finite number >= 0, got {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn checks_f32_features_and_weights() {
        let x = array![[1f32, 2.], [3., f32::NAN]];
        assert!(check_xy(x.view(), array![1., 2.].view()).is_err());
        assert!(check_features(array![[1f32]].view(), 2).is_err());
        assert!(check_sample_weight(array![1., -1.].view(), 2).is_err());
        assert!(check_sample_weight(array![0., 0.].view(), 2).is_err());
        assert!(check_sample_weight(array![1.].view(), 2).is_err());
        assert!(check_sample_weight(array![0., 2.].view(), 2).is_ok());
    }
}
