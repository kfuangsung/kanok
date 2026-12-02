//! Tree-ensemble bindings: fit functions returning fitted models.
//!
//! The scikit-learn-style estimators live in Python (`kanok/ensemble.py`).

use kanok_core::ensemble::{
    Forest, GradientBoosting, GradientBoostingClassifier, GradientBoostingRegressor, MaxSamples,
    RandomForestClassifier, RandomForestRegressor,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::prelude::*;

use crate::tree::{PyTree, class_criterion, max_features};
use crate::value_error;

type X<'py> = PyArrayLike2<'py, f32, AllowTypeChange>;
type Weights<'py> = Option<PyArrayLike1<'py, f64, AllowTypeChange>>;

/// A fitted random forest.
#[pyclass(name = "Forest", module = "kanok._kanok", frozen)]
pub struct PyForest {
    inner: Forest,
}

#[pymethods]
impl PyForest {
    /// Mean of the trees' leaf values: ``(n_samples, n_outputs)``.
    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.feature_importances().into_pyarray(py)
    }

    #[getter]
    fn n_estimators(&self) -> usize {
        self.inner.trees().len()
    }

    /// Tree ``i`` as a standalone fitted tree (a copy).
    fn tree(&self, i: usize) -> PyResult<PyTree> {
        let tree = self
            .inner
            .trees()
            .get(i)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err(format!("no tree {i}")))?;
        Ok(PyTree {
            inner: tree.clone(),
        })
    }
}

/// Fits a random-forest regressor. ``max_samples`` is a resolved count.
#[pyfunction]
#[pyo3(signature = (
    x, y, sample_weight = None, n_estimators = 100, bootstrap = true, max_samples = None,
    max_depth = None, min_samples_split = 2, min_samples_leaf = 1, max_features = None,
    min_impurity_decrease = 0.0, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn forest_regressor_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: PyArrayLike1<'py, f64, AllowTypeChange>,
    sample_weight: Weights<'py>,
    n_estimators: usize,
    bootstrap: bool,
    max_samples: Option<usize>,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    min_impurity_decrease: f64,
    random_state: u64,
) -> PyResult<PyForest> {
    let model = RandomForestRegressor::new()
        .n_estimators(n_estimators)
        .bootstrap(bootstrap)
        .max_samples(max_samples.map(MaxSamples::Count))
        .max_depth(max_depth)
        .min_samples_split(min_samples_split)
        .min_samples_leaf(min_samples_leaf)
        .max_features(self::max_features(max_features))
        .min_impurity_decrease(min_impurity_decrease)
        .random_state(random_state);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let inner = py
        .detach(|| model.fit_weighted(x, y, w))
        .map_err(value_error)?;
    Ok(PyForest { inner })
}

/// Fits a random-forest classifier on labels ``0..n_classes``.
#[pyfunction]
#[pyo3(signature = (
    x, y, sample_weight = None, criterion = "gini", n_estimators = 100, bootstrap = true,
    max_samples = None, max_depth = None, min_samples_split = 2, min_samples_leaf = 1,
    max_features = None, min_impurity_decrease = 0.0, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn forest_classifier_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: PyArrayLike1<'py, u32, AllowTypeChange>,
    sample_weight: Weights<'py>,
    criterion: &str,
    n_estimators: usize,
    bootstrap: bool,
    max_samples: Option<usize>,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    min_impurity_decrease: f64,
    random_state: u64,
) -> PyResult<PyForest> {
    let model = RandomForestClassifier::new()
        .criterion(class_criterion(criterion)?)
        .n_estimators(n_estimators)
        .bootstrap(bootstrap)
        .max_samples(max_samples.map(MaxSamples::Count))
        .max_depth(max_depth)
        .min_samples_split(min_samples_split)
        .min_samples_leaf(min_samples_leaf)
        .max_features(self::max_features(max_features))
        .min_impurity_decrease(min_impurity_decrease)
        .random_state(random_state);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let inner = py
        .detach(|| model.fit_weighted(x, y, w))
        .map_err(value_error)?;
    Ok(PyForest { inner })
}

/// A fitted gradient-boosting model.
#[pyclass(name = "GradientBoosting", module = "kanok._kanok", frozen)]
pub struct PyGradientBoosting {
    inner: GradientBoosting,
}

#[pymethods]
impl PyGradientBoosting {
    /// Raw scores ``(n_samples, n_columns)``: values, log-odds, or per-class scores.
    fn decision_function<'py>(
        &self,
        py: Python<'py>,
        x: X<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py
            .detach(|| self.inner.decision_function(x))
            .map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Values ``(n, 1)`` for regression, class probabilities ``(n, K)`` otherwise.
    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.feature_importances().into_pyarray(py)
    }

    #[getter]
    fn train_score<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.train_score().to_vec().into_pyarray(py)
    }

    #[getter]
    fn n_estimators(&self) -> usize {
        self.inner.stages().len()
    }

    /// Tree ``k`` of stage ``i`` (a copy).
    fn tree(&self, i: usize, k: usize) -> PyResult<PyTree> {
        let tree = self
            .inner
            .stages()
            .get(i)
            .and_then(|s| s.get(k))
            .ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err(format!("no tree ({i}, {k})"))
            })?;
        Ok(PyTree {
            inner: tree.clone(),
        })
    }
}

/// Fits gradient boosting with squared error.
#[pyfunction]
#[pyo3(signature = (
    x, y, sample_weight = None, n_estimators = 100, learning_rate = 0.1, subsample = 1.0,
    max_depth = Some(3), min_samples_split = 2, min_samples_leaf = 1, max_features = None,
    min_impurity_decrease = 0.0, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn gb_regressor_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: PyArrayLike1<'py, f64, AllowTypeChange>,
    sample_weight: Weights<'py>,
    n_estimators: usize,
    learning_rate: f64,
    subsample: f64,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    min_impurity_decrease: f64,
    random_state: u64,
) -> PyResult<PyGradientBoosting> {
    let model = GradientBoostingRegressor::new()
        .n_estimators(n_estimators)
        .learning_rate(learning_rate)
        .subsample(subsample)
        .max_depth(max_depth)
        .min_samples_split(min_samples_split)
        .min_samples_leaf(min_samples_leaf)
        .max_features(self::max_features(max_features))
        .min_impurity_decrease(min_impurity_decrease)
        .random_state(random_state);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let inner = py
        .detach(|| model.fit_weighted(x, y, w))
        .map_err(value_error)?;
    Ok(PyGradientBoosting { inner })
}

/// Fits gradient boosting with log loss on labels ``0..n_classes``.
#[pyfunction]
#[pyo3(signature = (
    x, y, sample_weight = None, n_estimators = 100, learning_rate = 0.1, subsample = 1.0,
    max_depth = Some(3), min_samples_split = 2, min_samples_leaf = 1, max_features = None,
    min_impurity_decrease = 0.0, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn gb_classifier_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: PyArrayLike1<'py, u32, AllowTypeChange>,
    sample_weight: Weights<'py>,
    n_estimators: usize,
    learning_rate: f64,
    subsample: f64,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    min_impurity_decrease: f64,
    random_state: u64,
) -> PyResult<PyGradientBoosting> {
    let model = GradientBoostingClassifier::new()
        .n_estimators(n_estimators)
        .learning_rate(learning_rate)
        .subsample(subsample)
        .max_depth(max_depth)
        .min_samples_split(min_samples_split)
        .min_samples_leaf(min_samples_leaf)
        .max_features(self::max_features(max_features))
        .min_impurity_decrease(min_impurity_decrease)
        .random_state(random_state);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let inner = py
        .detach(|| model.fit_weighted(x, y, w))
        .map_err(value_error)?;
    Ok(PyGradientBoosting { inner })
}
