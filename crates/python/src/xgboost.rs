//! XGBoost bindings: fit functions returning a fitted model.
//!
//! The scikit-learn-style estimators live in Python (`kanok/xgboost.py`).

use kanok_core::xgboost::{XgbClassifier, XgbModel, XgbRegressor};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f32, AllowTypeChange>;
type Values<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type Labels<'py> = PyArrayLike1<'py, u32, AllowTypeChange>;

/// A fitted XGBoost model.
#[pyclass(name = "XgbModel", module = "kanok._kanok", frozen)]
pub struct PyXgbModel {
    inner: XgbModel,
}

#[pymethods]
impl PyXgbModel {
    /// Values ``(n, 1)`` for regression, class probabilities ``(n, K)`` otherwise.
    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Sums of the trees, ``(n, columns)``.
    fn margin<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.margin(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.feature_importances().into_pyarray(py)
    }

    #[getter]
    fn eval_loss<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.eval_loss().to_vec().into_pyarray(py)
    }

    #[getter]
    fn best_iteration(&self) -> Option<usize> {
        self.inner.best_iteration()
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.trees().len()
    }

    /// Node arrays of tree ``t``; ``left`` is -1 for a leaf, and the right child is ``left + 1``.
    fn tree<'py>(&self, py: Python<'py>, t: usize) -> PyResult<Bound<'py, PyDict>> {
        let nodes = self
            .inner
            .trees()
            .get(t)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err(format!("no tree {t}")))?;
        let out = PyDict::new(py);
        let left = nodes.iter().map(|n| n.left.map_or(-1, i64::from));
        out.set_item("left", left.collect::<Vec<_>>().into_pyarray(py))?;
        let feature = nodes.iter().map(|n| i64::from(n.feature));
        out.set_item("feature", feature.collect::<Vec<_>>().into_pyarray(py))?;
        let default_left = nodes.iter().map(|n| n.default_left);
        out.set_item("default_left", default_left.collect::<Vec<_>>())?;
        for (name, values) in [
            ("threshold", nodes.iter().map(|n| n.threshold).collect()),
            ("value", nodes.iter().map(|n| n.value).collect()),
            ("gain", nodes.iter().map(|n| n.gain).collect()),
            ("cover", nodes.iter().map(|n| n.cover).collect::<Vec<f32>>()),
        ] {
            out.set_item(name, values.into_pyarray(py))?;
        }
        Ok(out)
    }
}

macro_rules! configure {
    ($model:expr, $kwargs:expr) => {{
        let k = $kwargs;
        $model
            .n_estimators(k.n_estimators)
            .learning_rate(k.learning_rate)
            .max_depth(k.max_depth)
            .max_bin(k.max_bin)
            .reg_lambda(k.reg_lambda)
            .reg_alpha(k.reg_alpha)
            .gamma(k.gamma)
            .min_child_weight(k.min_child_weight)
            .subsample(k.subsample)
            .colsample_bytree(k.colsample_bytree)
            .base_score(k.base_score)
            .early_stopping_rounds(k.early_stopping_rounds)
            .random_state(k.random_state)
    }};
}

/// The estimators' parameters, as a dict.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub struct Params {
    n_estimators: usize,
    learning_rate: f32,
    max_depth: usize,
    max_bin: usize,
    reg_lambda: f32,
    reg_alpha: f32,
    gamma: f32,
    min_child_weight: f32,
    subsample: f64,
    colsample_bytree: f64,
    base_score: Option<f64>,
    early_stopping_rounds: Option<usize>,
    random_state: u64,
}

/// Fits XGBoost with squared error; ``eval`` is ``(X, y)`` for early stopping.
#[pyfunction]
#[pyo3(signature = (x, y, params, sample_weight = None, eval = None))]
pub fn xgb_regressor_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: Values<'py>,
    params: Params,
    sample_weight: Option<Values<'py>>,
    eval: Option<(X<'py>, Values<'py>)>,
) -> PyResult<PyXgbModel> {
    let model = configure!(XgbRegressor::new(), params);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let eval = eval.as_ref().map(|(x, y)| (x.as_array(), y.as_array()));
    let inner = py
        .detach(|| model.fit_with(x, y, w, eval))
        .map_err(value_error)?;
    Ok(PyXgbModel { inner })
}

/// Fits XGBoost with log loss on labels ``0..n_classes``.
#[pyfunction]
#[pyo3(signature = (x, y, params, sample_weight = None, eval = None))]
pub fn xgb_classifier_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: Labels<'py>,
    params: Params,
    sample_weight: Option<Values<'py>>,
    eval: Option<(X<'py>, Labels<'py>)>,
) -> PyResult<PyXgbModel> {
    let model = configure!(XgbClassifier::new(), params);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let eval = eval.as_ref().map(|(x, y)| (x.as_array(), y.as_array()));
    let inner = py
        .detach(|| model.fit_with(x, y, w, eval))
        .map_err(value_error)?;
    Ok(PyXgbModel { inner })
}
