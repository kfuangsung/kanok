//! Decision-tree bindings: fit functions returning a fitted [`PyTree`].
//!
//! The scikit-learn-style estimators live in Python (`kanok/tree.py`); they
//! resolve parameters (`max_features="sqrt"`, fractions, `random_state=None`)
//! and labels, then call these.

use kanok_core::tree::{
    ClassCriterion, DecisionTreeClassifier, DecisionTreeRegressor, MaxFeatures, Tree,
};
use numpy::ndarray::{Array1, Array3};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f32, AllowTypeChange>;
type Weights<'py> = Option<PyArrayLike1<'py, f64, AllowTypeChange>>;

/// A fitted decision tree (see ``kanok.DecisionTreeClassifier`` /
/// ``kanok.DecisionTreeRegressor`` for the estimators).
#[pyclass(name = "Tree", module = "kanok._kanok", frozen)]
pub struct PyTree {
    pub(crate) inner: Tree,
}

#[pymethods]
impl PyTree {
    /// Leaf values for each row: ``(n_samples, n_outputs)`` (the prediction for
    /// regression, class probabilities for classification).
    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Id of the leaf each row falls into.
    fn apply<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let x = x.as_array();
        let leaves = py.detach(|| self.inner.apply(x)).map_err(value_error)?;
        Ok(leaves.mapv(|l| l as i64).into_pyarray(py))
    }

    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.feature_importances().into_pyarray(py)
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.inner.node_count()
    }

    #[getter]
    fn depth(&self) -> usize {
        self.inner.depth()
    }

    #[getter]
    fn n_leaves(&self) -> usize {
        self.inner.n_leaves()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn n_outputs(&self) -> usize {
        self.inner.n_outputs()
    }

    /// The node arrays, named and shaped like scikit-learn's ``tree_``
    /// (leaves: children ``-1``, feature ``-2``, threshold ``-2.0``).
    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let nodes = self.inner.nodes();
        let child = |pick: fn((usize, usize)) -> usize| -> Array1<i64> {
            nodes
                .iter()
                .map(|n| n.children.map_or(-1, |c| pick(c) as i64))
                .collect()
        };
        let out = PyDict::new(py);
        out.set_item("children_left", child(|c| c.0).into_pyarray(py))?;
        out.set_item("children_right", child(|c| c.1).into_pyarray(py))?;
        let feature: Array1<i64> = nodes
            .iter()
            .map(|n| n.children.map_or(-2, |_| n.feature as i64))
            .collect();
        out.set_item("feature", feature.into_pyarray(py))?;
        let threshold: Array1<f64> = nodes
            .iter()
            .map(|n| n.children.map_or(-2., |_| n.threshold))
            .collect();
        out.set_item("threshold", threshold.into_pyarray(py))?;
        let impurity: Array1<f64> = nodes.iter().map(|n| n.impurity).collect();
        out.set_item("impurity", impurity.into_pyarray(py))?;
        let n_samples: Array1<i64> = nodes.iter().map(|n| n.n_samples as i64).collect();
        out.set_item("n_node_samples", n_samples.into_pyarray(py))?;
        let weighted: Array1<f64> = nodes.iter().map(|n| n.weighted_n_samples).collect();
        out.set_item("weighted_n_node_samples", weighted.into_pyarray(py))?;
        let values = self.inner.values();
        let value = Array3::from_shape_fn((values.nrows(), 1, values.ncols()), |(i, _, j)| {
            values[[i, j]]
        });
        out.set_item("value", value.into_pyarray(py))?;
        Ok(out)
    }
}

pub(crate) fn max_features(k: Option<usize>) -> MaxFeatures {
    k.map_or(MaxFeatures::All, MaxFeatures::Count)
}

pub(crate) fn class_criterion(name: &str) -> PyResult<ClassCriterion> {
    match name {
        "gini" => Ok(ClassCriterion::Gini),
        "entropy" | "log_loss" => Ok(ClassCriterion::Entropy),
        other => Err(PyValueError::new_err(format!(
            "criterion must be \"gini\", \"entropy\" or \"log_loss\", got {other:?}"
        ))),
    }
}

/// Fits a regression tree (squared error). ``max_features`` is a count, or
/// ``None`` for all features.
#[pyfunction]
#[pyo3(signature = (
    x, y, sample_weight = None, max_depth = None, min_samples_split = 2,
    min_samples_leaf = 1, max_features = None, min_impurity_decrease = 0.0, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn tree_regressor_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: PyArrayLike1<'py, f64, AllowTypeChange>,
    sample_weight: Weights<'py>,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    min_impurity_decrease: f64,
    random_state: u64,
) -> PyResult<PyTree> {
    let model = DecisionTreeRegressor::new()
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
    Ok(PyTree { inner })
}

/// Fits a classification tree on labels ``0..n_classes``.
#[pyfunction]
#[pyo3(signature = (
    x, y, sample_weight = None, criterion = "gini", max_depth = None, min_samples_split = 2,
    min_samples_leaf = 1, max_features = None, min_impurity_decrease = 0.0, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn tree_classifier_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: PyArrayLike1<'py, u32, AllowTypeChange>,
    sample_weight: Weights<'py>,
    criterion: &str,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    min_impurity_decrease: f64,
    random_state: u64,
) -> PyResult<PyTree> {
    let model = DecisionTreeClassifier::new()
        .criterion(class_criterion(criterion)?)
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
    Ok(PyTree { inner })
}
