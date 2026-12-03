//! K-means bindings. The scikit-learn-style estimator lives in Python
//! (`kanok/cluster.py`).

use kanok_core::cluster::{KMeans, KMeansInit, KMeansModel, NInit};
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2, PyReadonlyArray1,
    PyReadonlyArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;

/// A fitted k-means model.
#[pyclass(name = "KMeansModel", module = "kanok._kanok", frozen)]
pub struct PyKMeansModel {
    inner: KMeansModel,
}

#[pymethods]
impl PyKMeansModel {
    /// A model fitted elsewhere (by ``kanok_gpu``).
    #[new]
    fn new(
        centers: PyReadonlyArray2<f64>,
        labels: PyReadonlyArray1<i32>,
        inertia: f64,
        n_iter: usize,
    ) -> Self {
        Self {
            inner: KMeansModel {
                centers: centers.as_array().to_owned(),
                labels: labels.as_array().mapv(|l| l as usize),
                inertia,
                n_iter,
            },
        }
    }

    #[getter]
    fn centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.centers.clone().into_pyarray(py)
    }

    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.inner.labels.mapv(|l| l as i32).into_pyarray(py)
    }

    #[getter]
    fn inertia(&self) -> f64 {
        self.inner.inertia
    }

    #[getter]
    fn n_iter(&self) -> usize {
        self.inner.n_iter
    }

    /// Nearest center of each row.
    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let x = x.as_array();
        let labels = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(labels.mapv(|l| l as i32).into_pyarray(py))
    }

    /// Distances to every center, ``(n_samples, n_clusters)``.
    fn transform<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.transform(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Minus the inertia of ``x``.
    #[pyo3(signature = (x, sample_weight = None))]
    fn score<'py>(
        &self,
        py: Python<'py>,
        x: X<'py>,
        sample_weight: Option<PyArrayLike1<'py, f64, AllowTypeChange>>,
    ) -> PyResult<f64> {
        let x = x.as_array();
        let w = sample_weight.as_ref().map(|w| w.as_array());
        py.detach(|| self.inner.score(x, w)).map_err(value_error)
    }
}

/// Fits k-means. ``init`` is ``"k-means++"``, ``"random"`` or an array of
/// centers; ``n_init=None`` means scikit-learn's ``"auto"``.
#[pyfunction]
#[pyo3(signature = (
    x, n_clusters = 8, init = None, n_init = None, max_iter = 300, tol = 1e-4,
    random_state = 0, sample_weight = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn kmeans_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    n_clusters: usize,
    init: Option<&Bound<'py, PyAny>>,
    n_init: Option<usize>,
    max_iter: usize,
    tol: f64,
    random_state: u64,
    sample_weight: Option<PyArrayLike1<'py, f64, AllowTypeChange>>,
) -> PyResult<PyKMeansModel> {
    let init = match init {
        None => KMeansInit::KMeansPlusPlus,
        Some(obj) => match obj.extract::<String>() {
            Ok(s) if s == "k-means++" => KMeansInit::KMeansPlusPlus,
            Ok(s) if s == "random" => KMeansInit::Random,
            Ok(s) => {
                return Err(PyValueError::new_err(format!(
                    "init must be \"k-means++\", \"random\" or an array, got {s:?}"
                )));
            }
            Err(_) => {
                let centers: PyReadonlyArray2<f64> = obj.extract()?;
                KMeansInit::Given(centers.as_array().to_owned())
            }
        },
    };
    let model = KMeans::new(n_clusters)
        .init(init)
        .n_init(n_init.map_or(NInit::Auto, NInit::Count))
        .max_iter(max_iter)
        .tol(tol)
        .random_state(random_state);
    let x = x.as_array();
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let inner = py
        .detach(|| model.fit_weighted(x, w))
        .map_err(value_error)?;
    Ok(PyKMeansModel { inner })
}
