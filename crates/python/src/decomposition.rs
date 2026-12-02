//! PCA binding: fits in Rust, returns the fitted arrays. The estimator
//! (`kanok/decomposition.py`) projects with NumPy, as scikit-learn does.

use kanok_core::decomposition::{NComponents, Pca, SvdSolver};
use numpy::{AllowTypeChange, IntoPyArray, PyArrayLike2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::value_error;

/// Fits PCA. Exactly one of ``n_components`` (a count) or ``variance_ratio``
/// may be given; neither keeps ``min(n_samples, n_features)``. Returns a dict
/// of the fitted attributes and the solver used.
#[pyfunction]
#[pyo3(signature = (
    x, n_components = None, variance_ratio = None, svd_solver = "auto", whiten = false,
    iterated_power = None, n_oversamples = 10, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn pca_fit<'py>(
    py: Python<'py>,
    x: PyArrayLike2<'py, f64, AllowTypeChange>,
    n_components: Option<usize>,
    variance_ratio: Option<f64>,
    svd_solver: &str,
    whiten: bool,
    iterated_power: Option<usize>,
    n_oversamples: usize,
    random_state: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let n = match (n_components, variance_ratio) {
        (Some(k), None) => NComponents::Count(k),
        (None, Some(f)) => NComponents::VarianceRatio(f),
        (None, None) => NComponents::All,
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "give n_components or variance_ratio, not both",
            ));
        }
    };
    let solver = match svd_solver {
        "auto" => SvdSolver::Auto,
        "full" => SvdSolver::Full,
        "covariance_eigh" => SvdSolver::CovarianceEigh,
        "randomized" => SvdSolver::Randomized,
        other => {
            return Err(PyValueError::new_err(format!(
                "svd_solver must be \"auto\", \"full\", \"covariance_eigh\" or \"randomized\", got {other:?}"
            )));
        }
    };
    let pca = Pca::new(n)
        .svd_solver(solver)
        .whiten(whiten)
        .iterated_power(iterated_power)
        .n_oversamples(n_oversamples)
        .random_state(random_state);
    let x = x.as_array();
    let m = py.detach(|| pca.fit(x)).map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("components", m.components.into_pyarray(py))?;
    out.set_item("explained_variance", m.explained_variance.into_pyarray(py))?;
    out.set_item(
        "explained_variance_ratio",
        m.explained_variance_ratio.into_pyarray(py),
    )?;
    out.set_item("singular_values", m.singular_values.into_pyarray(py))?;
    out.set_item("mean", m.mean.into_pyarray(py))?;
    out.set_item("noise_variance", m.noise_variance)?;
    out.set_item("n_samples", m.n_samples)?;
    let solver = match m.solver {
        SvdSolver::Full | SvdSolver::Auto => "full",
        SvdSolver::CovarianceEigh => "covariance_eigh",
        SvdSolver::Randomized => "randomized",
    };
    out.set_item("solver", solver)?;
    Ok(out)
}
