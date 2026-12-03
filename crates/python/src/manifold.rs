//! t-SNE and UMAP bindings: fit in Rust, return the fitted attributes. The
//! estimators live in Python (`kanok/manifold.py`).

use kanok_core::manifold::{Metric, Tsne, TsneInit, TsneMethod, Umap, UmapInit, UmapModel};
use numpy::ndarray::Array1;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;

pub(crate) fn metric(name: &str) -> PyResult<Metric> {
    match name {
        "euclidean" => Ok(Metric::Euclidean),
        "cosine" => Ok(Metric::Cosine),
        other => Err(PyValueError::new_err(format!(
            "metric must be \"euclidean\" or \"cosine\", got {other:?}"
        ))),
    }
}

fn method(name: &str) -> PyResult<TsneMethod> {
    match name {
        "barnes_hut" => Ok(TsneMethod::BarnesHut),
        "exact" => Ok(TsneMethod::Exact),
        other => Err(PyValueError::new_err(format!(
            "method must be \"barnes_hut\" or \"exact\", got {other:?}"
        ))),
    }
}

/// Runs t-SNE. ``init_array`` overrides ``init``. Returns a dict of the fitted attributes.
#[pyfunction]
#[pyo3(signature = (
    x, n_components = 2, perplexity = 30.0, early_exaggeration = 12.0, learning_rate = None,
    max_iter = 1000, n_iter_without_progress = 300, min_grad_norm = 1e-7, metric = "euclidean",
    init = "pca", init_array = None, method = "barnes_hut", angle = 0.5, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn tsne_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    n_components: usize,
    perplexity: f64,
    early_exaggeration: f64,
    learning_rate: Option<f64>,
    max_iter: usize,
    n_iter_without_progress: usize,
    min_grad_norm: f64,
    metric: &str,
    init: &str,
    init_array: Option<X<'py>>,
    method: &str,
    angle: f64,
    random_state: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let init = match (init_array, init) {
        (Some(y), _) => TsneInit::Array(y.as_array().to_owned()),
        (None, "pca") => TsneInit::Pca,
        (None, "random") => TsneInit::Random,
        (None, other) => {
            return Err(PyValueError::new_err(format!(
                "init must be \"pca\", \"random\" or an array, got {other:?}"
            )));
        }
    };
    let tsne = Tsne::new()
        .n_components(n_components)
        .perplexity(perplexity)
        .early_exaggeration(early_exaggeration)
        .learning_rate(learning_rate)
        .max_iter(max_iter)
        .n_iter_without_progress(n_iter_without_progress)
        .min_grad_norm(min_grad_norm)
        .metric(self::metric(metric)?)
        .init(init)
        .method(self::method(method)?)
        .angle(angle)
        .random_state(random_state);
    let x = x.as_array();
    let m = py.detach(|| tsne.fit(x)).map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("embedding", m.embedding.into_pyarray(py))?;
    out.set_item("kl_divergence", m.kl_divergence)?;
    out.set_item("n_iter", m.n_iter)?;
    out.set_item("learning_rate", m.learning_rate)?;
    Ok(out)
}

/// The t-SNE divergence at the map ``y`` and its gradient (used by the tests).
#[pyfunction]
#[pyo3(signature = (
    x, y, perplexity = 30.0, metric = "euclidean", method = "barnes_hut", angle = 0.5,
))]
pub fn tsne_objective<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: X<'py>,
    perplexity: f64,
    metric: &str,
    method: &str,
    angle: f64,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    let (x, y) = (x.as_array(), y.as_array());
    let tsne = Tsne::new()
        .n_components(y.ncols())
        .perplexity(perplexity)
        .metric(self::metric(metric)?)
        .method(self::method(method)?)
        .angle(angle);
    let (kl, grad) = py.detach(|| tsne.objective(x, y)).map_err(value_error)?;
    Ok((kl, grad.into_pyarray(py)))
}

/// A fitted UMAP map.
#[pyclass(name = "UmapModel", module = "kanok._kanok", frozen)]
pub struct PyUmapModel {
    inner: UmapModel,
}

#[pymethods]
impl PyUmapModel {
    #[getter]
    fn embedding<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        self.inner.embedding.clone().into_pyarray(py)
    }

    /// The graph in CSR form: ``(data, indices, indptr)``.
    #[allow(clippy::type_complexity)]
    fn graph<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i32>>,
        Bound<'py, PyArray1<i64>>,
    ) {
        let g = &self.inner.graph;
        (
            g.values.clone().into_pyarray(py),
            Array1::from_iter(g.columns.iter().map(|&c| c as i32)).into_pyarray(py),
            Array1::from_iter(g.starts.iter().map(|&s| s as i64)).into_pyarray(py),
        )
    }

    #[getter]
    fn sigmas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.sigmas.clone().into_pyarray(py)
    }

    #[getter]
    fn rhos<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.rhos.clone().into_pyarray(py)
    }

    /// Curve parameters of the map's similarity ``1 / (1 + a d^(2b))``.
    #[getter]
    fn ab(&self) -> (f64, f64) {
        (self.inner.a, self.inner.b)
    }

    #[getter]
    fn n_neighbors(&self) -> usize {
        self.inner.n_neighbors
    }

    fn transform<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let x = x.as_array();
        let y = py.detach(|| self.inner.transform(x)).map_err(value_error)?;
        Ok(y.into_pyarray(py))
    }
}

/// Runs UMAP. ``init_array`` overrides ``init``; ``neighbors`` lists each row's nearest rows
/// if they are known.
#[pyfunction]
#[pyo3(signature = (
    x, n_neighbors = 15, n_components = 2, metric = "euclidean", n_epochs = None,
    learning_rate = 1.0, init = "spectral", init_array = None, min_dist = 0.1, spread = 1.0,
    negative_sample_rate = 5, random_state = 0, reproducible = true, transform_seed = 42,
    neighbors = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn umap_fit(
    py: Python<'_>,
    x: X<'_>,
    n_neighbors: usize,
    n_components: usize,
    metric: &str,
    n_epochs: Option<usize>,
    learning_rate: f64,
    init: &str,
    init_array: Option<X<'_>>,
    min_dist: f64,
    spread: f64,
    negative_sample_rate: usize,
    random_state: u64,
    reproducible: bool,
    transform_seed: u64,
    neighbors: Option<PyReadonlyArray2<'_, u32>>,
) -> PyResult<PyUmapModel> {
    let init = match (init_array, init) {
        (Some(y), _) => UmapInit::Array(y.as_array().to_owned()),
        (None, "spectral") => UmapInit::Spectral,
        (None, "pca") => UmapInit::Pca,
        (None, "random") => UmapInit::Random,
        (None, other) => {
            return Err(PyValueError::new_err(format!(
                "init must be \"spectral\", \"pca\", \"random\" or an array, got {other:?}"
            )));
        }
    };
    let umap = Umap::new()
        .n_neighbors(n_neighbors)
        .n_components(n_components)
        .metric(self::metric(metric)?)
        .n_epochs(n_epochs)
        .learning_rate(learning_rate)
        .init(init)
        .min_dist(min_dist)
        .spread(spread)
        .negative_sample_rate(negative_sample_rate)
        .random_state(random_state)
        .reproducible(reproducible)
        .transform_seed(transform_seed);
    let x = x.as_array();
    let ids = neighbors.as_ref().map(|ids| ids.as_array());
    let inner = py
        .detach(|| match ids {
            Some(ids) => umap.fit_with_neighbors(x, ids),
            None => umap.fit(x),
        })
        .map_err(value_error)?;
    Ok(PyUmapModel { inner })
}
