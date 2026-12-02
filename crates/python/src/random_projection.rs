//! Random-projection bindings. The estimators live in Python
//! (`kanok/random_projection.py`).

use kanok_core::random_projection::{
    DenseProjection, Density, GaussianRandomProjection, ProjectionDim, SparseProjection,
    SparseRandomProjection,
};
use numpy::ndarray::Array1;
use numpy::{AllowTypeChange, IntoPyArray, PyArray2, PyArrayLike2};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::value_error;

type X<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;

enum Inner {
    Dense(DenseProjection),
    Sparse(SparseProjection),
}

/// A fitted random projection.
#[pyclass(name = "RandomProjection", module = "kanok._kanok", frozen)]
pub struct PyRandomProjection {
    inner: Inner,
}

#[pymethods]
impl PyRandomProjection {
    /// ``x @ components.T``.
    fn transform<'py>(&self, py: Python<'py>, x: X<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let out = py
            .detach(|| match &self.inner {
                Inner::Dense(p) => p.transform(x),
                Inner::Sparse(p) => p.transform(x),
            })
            .map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// The matrix as a dense ``(n_components, n_features)`` array.
    fn dense<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        match &self.inner {
            Inner::Dense(p) => p.components.clone().into_pyarray(py),
            Inner::Sparse(p) => p.to_dense().into_pyarray(py),
        }
    }

    /// Sparse only: ``(data, indices, indptr, shape)`` for a CSR matrix.
    fn csr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let Inner::Sparse(p) = &self.inner else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "a Gaussian projection is dense",
            ));
        };
        let idx = |v: &[usize]| Array1::from_iter(v.iter().map(|&i| i as i64)).into_pyarray(py);
        (
            Array1::from(p.data.clone()).into_pyarray(py),
            idx(&p.indices),
            idx(&p.indptr),
            (p.n_components, p.n_features),
        )
            .into_pyobject(py)
    }

    #[getter]
    fn n_components(&self) -> usize {
        match &self.inner {
            Inner::Dense(p) => p.components.nrows(),
            Inner::Sparse(p) => p.n_components,
        }
    }

    /// Fraction of nonzero entries (1 for Gaussian).
    #[getter]
    fn density(&self) -> f64 {
        match &self.inner {
            Inner::Dense(_) => 1.,
            Inner::Sparse(p) => p.density,
        }
    }
}

/// Draws a projection for data shaped like ``x``. ``n_components=None`` uses
/// the Johnson–Lindenstrauss bound for ``eps``; ``density=None`` is ``1/√d``.
#[pyfunction]
#[pyo3(signature = (x, sparse, n_components = None, eps = 0.1, density = None, random_state = 0))]
pub fn random_projection_fit<'py>(
    py: Python<'py>,
    x: X<'py>,
    sparse: bool,
    n_components: Option<usize>,
    eps: f64,
    density: Option<f64>,
    random_state: u64,
) -> PyResult<PyRandomProjection> {
    let dim = n_components.map_or(ProjectionDim::Auto { eps }, ProjectionDim::Count);
    let x = x.as_array();
    let inner = py
        .detach(|| {
            if sparse {
                SparseRandomProjection::new(dim)
                    .density(density.map_or(Density::Auto, Density::Value))
                    .random_state(random_state)
                    .fit(x)
                    .map(Inner::Sparse)
            } else {
                GaussianRandomProjection::new(dim)
                    .random_state(random_state)
                    .fit(x)
                    .map(Inner::Dense)
            }
        })
        .map_err(value_error)?;
    Ok(PyRandomProjection { inner })
}
