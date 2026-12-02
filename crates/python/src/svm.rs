//! SVM bindings. The scikit-learn-style estimators live in Python
//! (`kanok/svm.py`): they resolve `gamma`, labels and class weights, and apply
//! scikit-learn's sign convention for two classes.

use kanok_core::svm::{Kernel, Svc, SvcModel, Svr, SvrModel};
use numpy::ndarray::Array1;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
type Weights<'py> = Option<PyArrayLike1<'py, f64, AllowTypeChange>>;

fn kernel(name: &str, degree: u32, gamma: f64, coef0: f64) -> PyResult<Kernel> {
    match name {
        "linear" => Ok(Kernel::Linear),
        "poly" => Ok(Kernel::Poly {
            degree,
            gamma,
            coef0,
        }),
        "rbf" => Ok(Kernel::Rbf { gamma }),
        "sigmoid" => Ok(Kernel::Sigmoid { gamma, coef0 }),
        other => Err(PyValueError::new_err(format!(
            "kernel must be \"linear\", \"poly\", \"rbf\" or \"sigmoid\", got {other:?}"
        ))),
    }
}

fn indices<'py>(py: Python<'py>, v: &[usize]) -> Bound<'py, PyArray1<i32>> {
    Array1::from_iter(v.iter().map(|&i| i as i32)).into_pyarray(py)
}

/// A fitted support vector classifier, in libsvm's layout and signs.
#[pyclass(name = "SvcModel", module = "kanok._kanok", frozen)]
pub struct PySvcModel {
    inner: SvcModel,
}

#[pymethods]
impl PySvcModel {
    #[getter]
    fn support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        indices(py, &self.inner.support)
    }

    #[getter]
    fn support_vectors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.support_vectors.clone().into_pyarray(py)
    }

    #[getter]
    fn dual_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.dual_coef.clone().into_pyarray(py)
    }

    #[getter]
    fn intercept<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.intercept.clone().into_pyarray(py)
    }

    #[getter]
    fn n_support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        indices(py, &self.inner.n_support)
    }

    #[getter]
    fn n_iter<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        indices(py, &self.inner.n_iter)
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    /// One column per pair of classes ``a < b``; positive favors ``a``.
    fn decision_ovo<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py
            .detach(|| self.inner.decision_ovo(x))
            .map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// One column per class.
    fn decision_ovr<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py
            .detach(|| self.inner.decision_ovr(x))
            .map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Class index of each row.
    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let x = x.as_array();
        let labels = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(labels.mapv(|l| l as i32).into_pyarray(py))
    }
}

/// Fits a support vector classifier on labels ``0..n_classes``.
#[pyfunction]
#[pyo3(signature = (
    x, y, sample_weight = None, c = 1.0, kernel = "rbf", degree = 3, gamma = 1.0, coef0 = 0.0,
    tol = 1e-3, cache_size = 200.0, max_iter = None, shrinking = true,
))]
#[allow(clippy::too_many_arguments)]
pub fn svc_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: PyArrayLike1<'py, u32, AllowTypeChange>,
    sample_weight: Weights<'py>,
    c: f64,
    kernel: &str,
    degree: u32,
    gamma: f64,
    coef0: f64,
    tol: f64,
    cache_size: f64,
    max_iter: Option<usize>,
    shrinking: bool,
) -> PyResult<PySvcModel> {
    let model = Svc::new()
        .kernel(self::kernel(kernel, degree, gamma, coef0)?)
        .c(c)
        .tol(tol)
        .cache_size_mb(cache_size)
        .max_iter(max_iter)
        .shrinking(shrinking);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let inner = py
        .detach(|| model.fit_weighted(x, y, w))
        .map_err(value_error)?;
    Ok(PySvcModel { inner })
}

/// A fitted support vector regression.
#[pyclass(name = "SvrModel", module = "kanok._kanok", frozen)]
pub struct PySvrModel {
    inner: SvrModel,
}

#[pymethods]
impl PySvrModel {
    #[getter]
    fn support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        indices(py, &self.inner.support)
    }

    #[getter]
    fn support_vectors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.support_vectors.clone().into_pyarray(py)
    }

    #[getter]
    fn dual_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.dual_coef.clone().into_pyarray(py)
    }

    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }

    #[getter]
    fn n_iter(&self) -> usize {
        self.inner.n_iter
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }
}

/// Fits a support vector regression.
#[pyfunction]
#[pyo3(signature = (
    x, y, sample_weight = None, epsilon = 0.1, c = 1.0, kernel = "rbf", degree = 3, gamma = 1.0,
    coef0 = 0.0, tol = 1e-3, cache_size = 200.0, max_iter = None, shrinking = true,
))]
#[allow(clippy::too_many_arguments)]
pub fn svr_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: PyArrayLike1<'py, f64, AllowTypeChange>,
    sample_weight: Weights<'py>,
    epsilon: f64,
    c: f64,
    kernel: &str,
    degree: u32,
    gamma: f64,
    coef0: f64,
    tol: f64,
    cache_size: f64,
    max_iter: Option<usize>,
    shrinking: bool,
) -> PyResult<PySvrModel> {
    let model = Svr::new()
        .epsilon(epsilon)
        .kernel(self::kernel(kernel, degree, gamma, coef0)?)
        .c(c)
        .tol(tol)
        .cache_size_mb(cache_size)
        .max_iter(max_iter)
        .shrinking(shrinking);
    let (x, y) = (x.as_array(), y.as_array());
    let w = sample_weight.as_ref().map(|w| w.as_array());
    let inner = py
        .detach(|| model.fit_weighted(x, y, w))
        .map_err(value_error)?;
    Ok(PySvrModel { inner })
}
