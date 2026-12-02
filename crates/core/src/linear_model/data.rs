//! Input checks and centering shared by the linear models.

use ndarray::{Array1, ArrayView1, ArrayView2, Axis, CowArray, Ix1, Ix2};

use crate::KanokError;
use crate::linalg::standard;

/// Checks `x` (`n × d`) and `y` (`n`): matching lengths, non-empty, all finite.
pub(crate) fn check_xy(x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<(), KanokError> {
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
    if !x.iter().chain(y.iter()).all(|v| v.is_finite()) {
        return Err(KanokError::InvalidInput(
            "X and y must not contain NaN or infinity".into(),
        ));
    }
    Ok(())
}

/// Checks that `x` has the `d` features a model was fitted on, and is finite.
pub(crate) fn check_features(x: ArrayView2<f64>, d: usize) -> Result<(), KanokError> {
    if x.ncols() != d {
        return Err(KanokError::DimensionMismatch {
            expected: d,
            got: x.ncols(),
        });
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(KanokError::InvalidInput(
            "X must not contain NaN or infinity".into(),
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

/// Training data, centered when fitting an intercept.
///
/// Centering removes the intercept from the problem: fit `w` on
/// `X − x̄` and `y − ȳ`, then `b = ȳ − x̄·w`. The arrays are borrowed (no
/// copy) when there is nothing to subtract.
pub(crate) struct Centered<'a> {
    pub x: CowArray<'a, f64, Ix2>,
    pub y: CowArray<'a, f64, Ix1>,
    pub x_offset: Array1<f64>,
    pub y_offset: f64,
}

impl<'a> Centered<'a> {
    pub fn new(x: ArrayView2<'a, f64>, y: ArrayView1<'a, f64>, fit_intercept: bool) -> Self {
        if !fit_intercept {
            return Self {
                x: standard(x),
                y: y.into(),
                x_offset: Array1::zeros(x.ncols()),
                y_offset: 0.,
            };
        }
        let x_offset = x.mean_axis(Axis(0)).expect("x has samples");
        let y_offset = y.mean().expect("y has samples");
        Self {
            x: (&x - &x_offset).into(),
            y: (&y - y_offset).into(),
            x_offset,
            y_offset,
        }
    }

    /// The intercept that goes with coefficients fitted on the centered data.
    pub fn intercept(&self, coef: &Array1<f64>) -> f64 {
        self.y_offset - self.x_offset.dot(coef)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn rejects_bad_input() {
        let x = array![[1., 2.], [3., 4.]];
        assert!(check_xy(x.view(), array![1.].view()).is_err());
        assert!(check_xy(x.view(), array![1., f64::NAN].view()).is_err());
        assert!(check_xy(ndarray::Array2::zeros((0, 2)).view(), array![].view()).is_err());
        assert!(check_xy(ndarray::Array2::zeros((2, 0)).view(), array![1., 2.].view()).is_err());
        assert!(check_xy(x.view(), array![1., 2.].view()).is_ok());
        assert!(check_non_negative("alpha", -1.).is_err());
        assert!(check_non_negative("alpha", f64::INFINITY).is_err());
    }

    #[test]
    fn centering_and_intercept() {
        let x = array![[1., 10.], [3., 20.]];
        let y = array![5., 7.];
        let c = Centered::new(x.view(), y.view(), true);
        assert_eq!(c.x.to_owned(), array![[-1., -5.], [1., 5.]]);
        assert_eq!(c.y.to_owned(), array![-1., 1.]);
        assert_eq!(c.intercept(&array![1., 0.]), 6. - 2.);
        let raw = Centered::new(x.view(), y.view(), false);
        assert_eq!(raw.intercept(&array![1., 0.]), 0.);
        assert!(raw.x.is_view());
    }
}
