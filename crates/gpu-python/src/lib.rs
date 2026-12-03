//! Python bindings of `kanok-gpu`.

use kanok_gpu::{FlatIndex, GpuError, Metric};
use numpy::ndarray::{Array1, Array2, Axis, Ix1, Ix2};
use numpy::{AllowTypeChange, IntoPyArray, PyArray2, PyArrayLike2, PyArrayLikeDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

type X<'py> = PyArrayLike2<'py, f32, AllowTypeChange>;

fn py_error(error: GpuError) -> PyErr {
    match error {
        GpuError::InvalidInput(msg) => PyValueError::new_err(msg),
        GpuError::Device(_) => PyRuntimeError::new_err(error.to_string()),
    }
}

/// Whether a CUDA device can be used.
#[pyfunction]
fn is_available(py: Python<'_>) -> bool {
    py.detach(kanok_gpu::is_available)
}

/// The matrix product ``a @ b`` on the GPU, in float32.
#[pyfunction]
fn gemm<'py>(py: Python<'py>, a: X<'py>, b: X<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (a, b) = (a.as_array(), b.as_array());
    let z = py.detach(|| kanok_gpu::gemm(a, b)).map_err(py_error)?;
    Ok(z.into_pyarray(py))
}

/// Exact top-k search: the GPU finds where the best rows are, the CPU scores them.
///
/// Args:
///     dim: vector length.
///     metric: ``"cosine"`` (scores are similarities, higher is better) or
///         ``"euclidean"`` (scores are distances, lower is better).
#[pyclass(name = "FlatIndex", module = "kanok_gpu", subclass)]
struct PyFlatIndex {
    inner: FlatIndex,
}

#[pymethods]
impl PyFlatIndex {
    #[new]
    #[pyo3(signature = (dim, metric = "cosine"))]
    fn new(dim: usize, metric: &str) -> PyResult<Self> {
        let metric = match metric {
            "cosine" => Metric::Cosine,
            "euclidean" => Metric::Euclidean,
            other => {
                return Err(PyValueError::new_err(format!(
                    "metric must be \"cosine\" or \"euclidean\", got {other:?}"
                )));
            }
        };
        let inner = FlatIndex::new(dim, metric).map_err(py_error)?;
        Ok(Self { inner })
    }

    /// Appends rows; their ids continue from ``len(index)``.
    fn add(&mut self, py: Python<'_>, embeddings: X<'_>) -> PyResult<()> {
        let view = embeddings.as_array();
        let inner = &mut self.inner;
        py.detach(|| inner.add(view)).map_err(py_error)
    }

    /// The ``k`` best rows: ``(indices, scores)``, best first.
    ///
    /// A 1-D query gives 1-D arrays; a 2-D batch gives ``(n_queries, min(k, len))`` arrays.
    fn search<'py>(
        &self,
        py: Python<'py>,
        queries: PyArrayLikeDyn<'py, f32, AllowTypeChange>,
        k: usize,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let view = queries.as_array();
        let one = view.ndim() == 1;
        let batch = match view.ndim() {
            1 => view
                .into_dimensionality::<Ix1>()
                .expect("1-D")
                .insert_axis(Axis(0)),
            2 => view.into_dimensionality::<Ix2>().expect("2-D"),
            n => {
                return Err(PyValueError::new_err(format!(
                    "queries must be 1-D or 2-D, got {n}-D"
                )));
            }
        };
        let hits = py
            .detach(|| self.inner.search_batch(batch, k))
            .map_err(py_error)?;
        let width = k.min(self.inner.len());
        let ids = hits.iter().flatten().map(|h| h.0 as i64);
        let scores = hits.iter().flatten().map(|h| h.1);
        if one {
            let (ids, scores) = (Array1::from_iter(ids), Array1::from_iter(scores));
            return (ids.into_pyarray(py), scores.into_pyarray(py)).into_pyobject(py);
        }
        let shape = (hits.len(), width);
        let ids = Array2::from_shape_vec(shape, ids.collect()).expect("k hits per query");
        let scores = Array2::from_shape_vec(shape, scores.collect()).expect("k hits per query");
        (ids.into_pyarray(py), scores.into_pyarray(py)).into_pyobject(py)
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

#[pymodule]
fn _kanok_gpu(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(is_available, m)?)?;
    m.add_function(wrap_pyfunction!(gemm, m)?)?;
    m.add_class::<PyFlatIndex>()
}
