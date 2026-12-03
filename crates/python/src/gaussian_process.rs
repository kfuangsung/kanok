//! Gaussian process bindings. The scikit-learn-style estimator lives in Python
//! (`kanok/gaussian_process.py`).

use kanok_core::gaussian_process::{
    Bounds, GaussianProcessRegressor, GprModel, Hyperparameters, Kernel,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
type V<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;

fn kernel(name: &str) -> PyResult<Kernel> {
    match name {
        "rbf" => Ok(Kernel::Rbf),
        "matern12" => Ok(Kernel::Matern12),
        "matern32" => Ok(Kernel::Matern32),
        "matern52" => Ok(Kernel::Matern52),
        other => Err(PyValueError::new_err(format!(
            "kernel must be \"rbf\", \"matern12\", \"matern32\" or \"matern52\", got {other:?}"
        ))),
    }
}

fn bounds(b: Option<(f64, f64)>) -> Bounds {
    b.map_or(Bounds::Fixed, |(lo, hi)| Bounds::Range(lo, hi))
}

/// A fitted Gaussian process regression.
#[pyclass(name = "GprModel", module = "kanok._kanok", frozen)]
pub struct PyGprModel {
    inner: GprModel,
}

#[pymethods]
impl PyGprModel {
    #[getter]
    fn variance(&self) -> f64 {
        self.inner.hyperparameters.variance
    }

    #[getter]
    fn length_scale<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner
            .hyperparameters
            .length_scale
            .clone()
            .into_pyarray(py)
    }

    #[getter]
    fn noise(&self) -> f64 {
        self.inner.hyperparameters.noise
    }

    #[getter]
    fn theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.theta.clone().into_pyarray(py)
    }

    #[getter]
    fn dual_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.dual_coef.clone().into_pyarray(py)
    }

    #[getter]
    fn cholesky<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.cholesky().into_pyarray(py)
    }

    #[getter]
    fn log_marginal_likelihood(&self) -> f64 {
        self.inner.log_marginal_likelihood
    }

    #[getter]
    fn n_iter(&self) -> usize {
        self.inner.n_iter
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    /// Value and gradient at ``theta`` (logs of the free hyperparameters).
    fn log_marginal_likelihood_at<'py>(
        &self,
        py: Python<'py>,
        theta: V<'py>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let theta = theta.as_array();
        let (value, grad) = py
            .detach(|| self.inner.log_marginal_likelihood_at(theta))
            .map_err(value_error)?;
        Ok((value, grad.into_pyarray(py)))
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array();
        let out = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Mean and standard deviation.
    #[allow(clippy::type_complexity)]
    fn predict_std<'py>(
        &self,
        py: Python<'py>,
        x: X<'py>,
        include_noise: bool,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let x = x.as_array();
        let (mean, std) = py
            .detach(|| self.inner.predict_std(x, include_noise))
            .map_err(value_error)?;
        Ok((mean.into_pyarray(py), std.into_pyarray(py)))
    }

    /// Mean and covariance matrix.
    #[allow(clippy::type_complexity)]
    fn predict_cov<'py>(
        &self,
        py: Python<'py>,
        x: X<'py>,
        include_noise: bool,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let x = x.as_array();
        let (mean, cov) = py
            .detach(|| self.inner.predict_cov(x, include_noise))
            .map_err(value_error)?;
        Ok((mean.into_pyarray(py), cov.into_pyarray(py)))
    }
}

/// Fits a Gaussian process regression. Bounds of ``None`` fix a hyperparameter.
#[pyfunction]
#[pyo3(signature = (
    x, y, *, kernel, ard, variance, length_scale, noise, variance_bounds, length_scale_bounds,
    noise_bounds, alpha, optimize, n_restarts, normalize_y, random_state,
))]
#[allow(clippy::too_many_arguments)]
pub fn gpr_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: V<'py>,
    kernel: &str,
    ard: bool,
    variance: f64,
    length_scale: Vec<f64>,
    noise: f64,
    variance_bounds: Option<(f64, f64)>,
    length_scale_bounds: Option<(f64, f64)>,
    noise_bounds: Option<(f64, f64)>,
    alpha: f64,
    optimize: bool,
    n_restarts: usize,
    normalize_y: bool,
    random_state: u64,
) -> PyResult<PyGprModel> {
    let gp = GaussianProcessRegressor::new(self::kernel(kernel)?)
        .hyperparameters(Hyperparameters {
            variance,
            length_scale,
            noise,
        })
        .ard(ard)
        .variance_bounds(bounds(variance_bounds))
        .length_scale_bounds(bounds(length_scale_bounds))
        .noise_bounds(bounds(noise_bounds))
        .alpha(alpha)
        .optimize(optimize)
        .n_restarts(n_restarts)
        .normalize_y(normalize_y)
        .random_state(random_state);
    let (x, y) = (x.as_array(), y.as_array());
    let inner = py.detach(|| gp.fit(x, y)).map_err(value_error)?;
    Ok(PyGprModel { inner })
}
