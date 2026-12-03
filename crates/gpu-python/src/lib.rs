//! Python bindings of `kanok-gpu`.

use kanok_core::cluster::{KMeans, KMeansInit, NInit};
use kanok_core::decomposition::{NComponents, Pca};
use kanok_gpu::{FlatIndex, GpuError, Metric};
use numpy::ndarray::{Array1, Array2, Axis, Ix1, Ix2};
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2, PyArrayLikeDyn,
    PyReadonlyArray2,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

type X<'py> = PyArrayLike2<'py, f32, AllowTypeChange>;
type X64<'py> = PyArrayLike2<'py, f64, AllowTypeChange>;
/// Centers, labels, inertia, iterations.
type KMeansFit<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<i32>>,
    f64,
    usize,
);

fn py_error(error: GpuError) -> PyErr {
    match error {
        GpuError::InvalidInput(msg) => PyValueError::new_err(msg),
        GpuError::Device(_) => PyRuntimeError::new_err(error.to_string()),
    }
}

fn metric(name: &str) -> PyResult<Metric> {
    match name {
        "cosine" => Ok(Metric::Cosine),
        "euclidean" => Ok(Metric::Euclidean),
        other => Err(PyValueError::new_err(format!(
            "metric must be \"cosine\" or \"euclidean\", got {other:?}"
        ))),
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

/// The ``k`` nearest rows of each row (itself included), closest first, as uint32 ids.
#[pyfunction]
#[pyo3(signature = (x, k, metric = "euclidean"))]
fn knn<'py>(
    py: Python<'py>,
    x: X64<'py>,
    k: usize,
    metric: &str,
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let metric = self::metric(metric)?;
    let x = x.as_array();
    let ids = py
        .detach(|| kanok_gpu::knn(x, k, metric))
        .map_err(py_error)?;
    Ok(ids.into_pyarray(py))
}

/// Fits k-means: ``(centers, labels, inertia, n_iter)``. The arguments are those of
/// ``kanok.KMeans``, with ``n_init=None`` for ``"auto"``.
#[pyfunction]
#[pyo3(signature = (
    x, n_clusters = 8, init = None, n_init = None, max_iter = 300, tol = 1e-4,
    random_state = 0, sample_weight = None,
))]
#[allow(clippy::too_many_arguments)]
fn kmeans_fit<'py>(
    py: Python<'py>,
    x: X64<'py>,
    n_clusters: usize,
    init: Option<&Bound<'py, PyAny>>,
    n_init: Option<usize>,
    max_iter: usize,
    tol: f64,
    random_state: u64,
    sample_weight: Option<PyArrayLike1<'py, f64, AllowTypeChange>>,
) -> PyResult<KMeansFit<'py>> {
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
    let fit = py
        .detach(|| kanok_gpu::kmeans(&model, x, w))
        .map_err(py_error)?;
    let labels = fit.labels.mapv(|l| l as i32);
    Ok((
        fit.centers.into_pyarray(py),
        labels.into_pyarray(py),
        fit.inertia,
        fit.n_iter,
    ))
}

/// Fits PCA by the randomized solver; returns a dict of the fitted attributes. The
/// arguments are those of ``kanok.PCA``.
#[pyfunction]
#[pyo3(signature = (
    x, n_components = None, variance_ratio = None, svd_solver = "randomized", whiten = false,
    iterated_power = None, n_oversamples = 10, random_state = 0,
))]
#[allow(clippy::too_many_arguments)]
fn pca_fit<'py>(
    py: Python<'py>,
    x: X64<'py>,
    n_components: Option<usize>,
    variance_ratio: Option<f64>,
    svd_solver: &str,
    whiten: bool,
    iterated_power: Option<usize>,
    n_oversamples: usize,
    random_state: u64,
) -> PyResult<Bound<'py, PyDict>> {
    if svd_solver != "randomized" {
        return Err(PyValueError::new_err(
            "the GPU has only the randomized solver",
        ));
    }
    let n = match (n_components, variance_ratio) {
        (Some(k), _) => NComponents::Count(k),
        (None, Some(f)) => NComponents::VarianceRatio(f),
        (None, None) => NComponents::All,
    };
    let model = Pca::new(n)
        .whiten(whiten)
        .iterated_power(iterated_power)
        .n_oversamples(n_oversamples)
        .random_state(random_state);
    let x = x.as_array();
    let m = py.detach(|| kanok_gpu::pca(&model, x)).map_err(py_error)?;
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
    out.set_item("solver", "randomized")?;
    Ok(out)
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
        let inner = FlatIndex::new(dim, self::metric(metric)?).map_err(py_error)?;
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

    /// Vector length.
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
    m.add_function(wrap_pyfunction!(knn, m)?)?;
    m.add_function(wrap_pyfunction!(kmeans_fit, m)?)?;
    m.add_function(wrap_pyfunction!(pca_fit, m)?)?;
    m.add_class::<PyFlatIndex>()
}
