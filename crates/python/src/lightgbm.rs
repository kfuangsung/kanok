//! LightGBM bindings: fit functions returning a fitted model.
//!
//! The scikit-learn-style estimators live in Python (`kanok/lightgbm.py`).

use kanok_core::lightgbm::{
    Importance, LgbmClassifier, LgbmModel, LgbmRegressor, Missing, Sampling,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f32, AllowTypeChange>;
type Values<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
type Labels<'py> = PyArrayLike1<'py, u32, AllowTypeChange>;

/// A fitted LightGBM model.
#[pyclass(name = "LgbmModel", module = "kanok._kanok", frozen)]
pub struct PyLgbmModel {
    inner: LgbmModel,
}

#[pymethods]
impl PyLgbmModel {
    /// Values ``(n, 1)`` for regression, class probabilities ``(n, K)`` otherwise.
    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Sums of the trees, ``(n, columns)``.
    fn margin<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.margin(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Splits per feature (``"split"``) or their total gain (``"gain"``).
    fn feature_importances<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let kind = match kind {
            "split" => Importance::Split,
            "gain" => Importance::Gain,
            _ => {
                let what = format!("unknown importance type {kind:?}");
                return Err(pyo3::exceptions::PyValueError::new_err(what));
            }
        };
        Ok(self.inner.feature_importances(kind).into_pyarray(py))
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
        let count = nodes.iter().map(|n| i64::from(n.count));
        out.set_item("count", count.collect::<Vec<_>>().into_pyarray(py))?;
        let default_left = nodes.iter().map(|n| n.default_left);
        out.set_item("default_left", default_left.collect::<Vec<_>>())?;
        let nan = nodes.iter().map(|n| n.missing == Missing::NaN);
        out.set_item("missing_nan", nan.collect::<Vec<_>>())?;
        let categories = nodes.iter().map(|n| n.categories.clone());
        out.set_item("categories", categories.collect::<Vec<_>>())?;
        for (name, values) in [
            ("threshold", nodes.iter().map(|n| n.threshold).collect()),
            ("value", nodes.iter().map(|n| n.value).collect()),
            ("gain", nodes.iter().map(|n| f64::from(n.gain)).collect()),
            (
                "weight",
                nodes.iter().map(|n| n.weight).collect::<Vec<f64>>(),
            ),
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
            .num_leaves(k.num_leaves)
            .max_depth(k.max_depth)
            .max_bin(k.max_bin)
            .subsample_for_bin(k.subsample_for_bin)
            .min_split_gain(k.min_split_gain)
            .min_child_weight(k.min_child_weight)
            .min_child_samples(k.min_child_samples)
            .subsample(k.subsample)
            .subsample_freq(k.subsample_freq)
            .colsample_bytree(k.colsample_bytree)
            .reg_alpha(k.reg_alpha)
            .reg_lambda(k.reg_lambda)
            .early_stopping_round(k.early_stopping_round)
            .random_state(k.random_state)
            .categorical_feature(k.categorical_feature)
            .max_cat_to_onehot(k.max_cat_to_onehot)
            .max_cat_threshold(k.max_cat_threshold)
            .cat_smooth(k.cat_smooth)
            .cat_l2(k.cat_l2)
            .min_data_per_group(k.min_data_per_group)
            .data_sample_strategy(if k.data_sample_strategy == "goss" {
                Sampling::Goss
            } else {
                Sampling::Bagging
            })
            .top_rate(k.top_rate)
            .other_rate(k.other_rate)
    }};
}

/// The estimators' parameters, as a dict.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub struct Params {
    n_estimators: usize,
    learning_rate: f64,
    num_leaves: usize,
    max_depth: Option<usize>,
    max_bin: usize,
    subsample_for_bin: usize,
    min_split_gain: f64,
    min_child_weight: f64,
    min_child_samples: usize,
    subsample: f64,
    subsample_freq: usize,
    colsample_bytree: f64,
    reg_alpha: f64,
    reg_lambda: f64,
    early_stopping_round: Option<usize>,
    random_state: Option<i32>,
    categorical_feature: Vec<usize>,
    max_cat_to_onehot: usize,
    max_cat_threshold: usize,
    cat_smooth: f64,
    cat_l2: f64,
    min_data_per_group: usize,
    /// ``"bagging"`` or ``"goss"``.
    data_sample_strategy: String,
    top_rate: f64,
    other_rate: f64,
}

/// Fits LightGBM with squared error; ``eval`` is ``(X, y)`` for early stopping.
#[pyfunction]
#[pyo3(signature = (x, y, params, sample_weight = None, eval = None))]
pub fn lgbm_regressor_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: Values<'py>,
    params: Params,
    sample_weight: Option<Values<'py>>,
    eval: Option<(X<'py>, Values<'py>)>,
) -> PyResult<PyLgbmModel> {
    let model = configure!(LgbmRegressor::new(), params);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let eval = eval.as_ref().map(|(x, y)| (x.as_array(), y.as_array()));
    let inner = py
        .detach(|| model.fit_with(x, y, w, eval))
        .map_err(value_error)?;
    Ok(PyLgbmModel { inner })
}

/// Fits LightGBM with log loss on labels ``0..n_classes``.
#[pyfunction]
#[pyo3(signature = (x, y, params, sample_weight = None, eval = None))]
pub fn lgbm_classifier_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: Labels<'py>,
    params: Params,
    sample_weight: Option<Values<'py>>,
    eval: Option<(X<'py>, Labels<'py>)>,
) -> PyResult<PyLgbmModel> {
    let model = configure!(LgbmClassifier::new(), params);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let eval = eval.as_ref().map(|(x, y)| (x.as_array(), y.as_array()));
    let inner = py
        .detach(|| model.fit_with(x, y, w, eval))
        .map_err(value_error)?;
    Ok(PyLgbmModel { inner })
}
