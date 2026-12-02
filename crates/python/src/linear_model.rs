//! Fit functions for the linear models.
//!
//! The scikit-learn-style estimator classes live in Python
//! (`kanok/linear_model.py`): they handle parameters, labels and predictions,
//! and call these functions for the actual fitting.

use kanok_core::linear_model::{
    Lasso, LinearRegression, LinearSolver, LogisticRegression, LogisticSolver, Ridge,
};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1, PyArrayLike2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
type Y<'py> = PyArrayLike1<'py, f64, AllowTypeChange>;
/// `(coef, intercept, n_iter, converged)`.
type Fitted<'py> = (Bound<'py, PyArray1<f64>>, f64, usize, bool);

fn unknown_solver(solver: &str, allowed: &str) -> PyErr {
    PyValueError::new_err(format!("solver must be one of {allowed}, got {solver:?}"))
}

/// Ordinary least squares. ``solver`` is ``"lstsq"`` (SVD) or ``"gd"``.
#[pyfunction]
#[pyo3(signature = (x, y, fit_intercept = true, solver = "lstsq", max_iter = 10_000, tol = 1e-6))]
pub fn linear_regression_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: Y<'py>,
    fit_intercept: bool,
    solver: &str,
    max_iter: usize,
    tol: f64,
) -> PyResult<Fitted<'py>> {
    let solver = match solver {
        "lstsq" => LinearSolver::Lstsq,
        "gd" => LinearSolver::GradientDescent,
        other => return Err(unknown_solver(other, "\"lstsq\", \"gd\"")),
    };
    let model = LinearRegression::new()
        .fit_intercept(fit_intercept)
        .solver(solver)
        .max_iter(max_iter)
        .tol(tol);
    let (x, y) = (x.as_array(), y.as_array());
    let m = py.detach(|| model.fit(x, y)).map_err(value_error)?;
    Ok((m.coef.into_pyarray(py), m.intercept, m.n_iter, m.converged))
}

/// Ridge regression (Cholesky, SVD fallback).
#[pyfunction]
#[pyo3(signature = (x, y, alpha = 1.0, fit_intercept = true))]
pub fn ridge_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: Y<'py>,
    alpha: f64,
    fit_intercept: bool,
) -> PyResult<Fitted<'py>> {
    let model = Ridge::new().alpha(alpha).fit_intercept(fit_intercept);
    let (x, y) = (x.as_array(), y.as_array());
    let m = py.detach(|| model.fit(x, y)).map_err(value_error)?;
    Ok((m.coef.into_pyarray(py), m.intercept, m.n_iter, m.converged))
}

/// Lasso by coordinate descent.
#[pyfunction]
#[pyo3(signature = (x, y, alpha = 1.0, fit_intercept = true, max_iter = 1000, tol = 1e-4))]
pub fn lasso_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: Y<'py>,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
) -> PyResult<Fitted<'py>> {
    let model = Lasso::new()
        .alpha(alpha)
        .fit_intercept(fit_intercept)
        .max_iter(max_iter)
        .tol(tol);
    let (x, y) = (x.as_array(), y.as_array());
    let m = py.detach(|| model.fit(x, y)).map_err(value_error)?;
    Ok((m.coef.into_pyarray(py), m.intercept, m.n_iter, m.converged))
}

/// Binary logistic regression on 0/1 labels. ``solver`` is ``"newton"`` or ``"gd"``.
#[pyfunction]
#[pyo3(signature = (x, y, c = 1.0, fit_intercept = true, solver = "newton", max_iter = 100, tol = 1e-4))]
#[allow(clippy::too_many_arguments)]
pub fn logistic_regression_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    y: Y<'py>,
    c: f64,
    fit_intercept: bool,
    solver: &str,
    max_iter: usize,
    tol: f64,
) -> PyResult<Fitted<'py>> {
    let solver = match solver {
        "newton" => LogisticSolver::Newton,
        "gd" => LogisticSolver::GradientDescent,
        other => return Err(unknown_solver(other, "\"newton\", \"gd\"")),
    };
    let model = LogisticRegression::new()
        .c(c)
        .fit_intercept(fit_intercept)
        .solver(solver)
        .max_iter(max_iter)
        .tol(tol);
    let (x, y) = (x.as_array(), y.as_array());
    let m = py.detach(|| model.fit(x, y)).map_err(value_error)?;
    Ok((m.coef.into_pyarray(py), m.intercept, m.n_iter, m.converged))
}
