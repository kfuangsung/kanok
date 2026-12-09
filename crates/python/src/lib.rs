//! Python bindings for kanok-core (`import kanok`).
//!
//! Heavy work runs with the GIL released (`py.detach`), so other Python
//! threads keep running while Rust (and rayon) does the search.

use kanok_core::KanokError;
use kanok_core::retrieval::{Bm25, CosineIndex, Hnsw};
use numpy::ndarray::{Array2, ArrayView1, ArrayView2, Ix1, Ix2};
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike2, PyArrayLikeDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

mod bayes_opt;
mod cluster;
mod decomposition;
mod ensemble;
mod gaussian_process;
mod lightgbm;
mod linear_model;
mod manifold;
mod random_projection;
mod svm;
mod tree;
mod xgboost;

fn value_error(err: KanokError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// A query argument that may hold one vector (1-D) or many (2-D).
enum Queries<'a> {
    One(ArrayView1<'a, f32>),
    Many(ArrayView2<'a, f32>),
}

impl<'a> Queries<'a> {
    fn from_view(view: numpy::ndarray::ArrayViewD<'a, f32>) -> PyResult<Self> {
        match view.ndim() {
            1 => Ok(Self::One(
                view.into_dimensionality::<Ix1>().expect("ndim checked"),
            )),
            2 => Ok(Self::Many(
                view.into_dimensionality::<Ix2>().expect("ndim checked"),
            )),
            n => Err(PyValueError::new_err(format!(
                "queries must be 1-D (one query) or 2-D (one per row), got {n}-D"
            ))),
        }
    }
}

/// Turns ranked hits into `(indices, scores)` NumPy arrays.
///
/// One query gives 1-D arrays; many queries give `(n_queries, width)` arrays.
/// Rows shorter than `width` are padded with index `-1` and score `NaN`.
fn hits_1d<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    hits: Vec<(usize, T)>,
) -> PyResult<Bound<'py, PyTuple>> {
    let (ids, scores): (Vec<i64>, Vec<T>) = hits.into_iter().map(|(i, s)| (i as i64, s)).unzip();
    (ids.into_pyarray(py), scores.into_pyarray(py)).into_pyobject(py)
}

fn hits_2d<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    hits: Vec<Vec<(usize, T)>>,
    width: usize,
    pad: T,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut ids = Array2::<i64>::from_elem((hits.len(), width), -1);
    let mut scores = Array2::<T>::from_elem((hits.len(), width), pad);
    for (row, row_hits) in hits.into_iter().enumerate() {
        for (col, (i, s)) in row_hits.into_iter().take(width).enumerate() {
            ids[(row, col)] = i as i64;
            scores[(row, col)] = s;
        }
    }
    (ids.into_pyarray(py), scores.into_pyarray(py)).into_pyobject(py)
}

/// Okapi BM25 keyword search with Lucene's IDF: ``ln(1 + (N - n + 0.5) / (n + 0.5))``.
///
/// Args:
///     corpus: pre-tokenized documents, one ``list[str]`` per document.
///     k1: term-frequency saturation (>= 0). Default 1.5.
///     b: document-length normalization in [0, 1]. Default 0.75.
#[pyclass(name = "BM25", module = "kanok._kanok", frozen)]
struct PyBm25 {
    inner: Bm25,
}

#[pymethods]
impl PyBm25 {
    #[new]
    #[pyo3(signature = (corpus, k1 = 1.5, b = 0.75))]
    fn new(py: Python<'_>, corpus: Vec<Vec<String>>, k1: f64, b: f64) -> PyResult<Self> {
        if !(k1 >= 0.0 && k1.is_finite()) {
            return Err(PyValueError::new_err(format!("k1 must be >= 0, got {k1}")));
        }
        if !(0.0..=1.0).contains(&b) {
            return Err(PyValueError::new_err(format!(
                "b must be in [0, 1], got {b}"
            )));
        }
        let inner = py.detach(|| Bm25::builder().k1(k1).b(b).build(corpus));
        Ok(Self { inner })
    }

    /// BM25 score of every document for one tokenized query. Shape ``(n_docs,)``.
    fn get_scores<'py>(&self, py: Python<'py>, query: Vec<String>) -> Bound<'py, PyArray1<f64>> {
        py.detach(|| self.inner.get_scores(&query)).into_pyarray(py)
    }

    /// Scores for many queries, in parallel. Shape ``(n_queries, n_docs)``.
    fn get_batch_scores<'py>(
        &self,
        py: Python<'py>,
        queries: Vec<Vec<String>>,
    ) -> Bound<'py, PyArray2<f64>> {
        let n_docs = self.inner.len();
        let scores = py.detach(|| {
            let rows = self.inner.get_batch_scores(&queries);
            Array2::from_shape_vec((rows.len(), n_docs), rows.concat()).expect("one row per query")
        });
        scores.into_pyarray(py)
    }

    /// The ``k`` best documents: ``(indices, scores)``, best first.
    ///
    /// ``query`` is one tokenized query (``list[str]``) giving 1-D arrays, or a list
    /// of them giving ``(n_queries, min(k, n_docs))`` arrays.
    fn top_k<'py>(
        &self,
        py: Python<'py>,
        query: &Bound<'py, PyAny>,
        k: usize,
    ) -> PyResult<Bound<'py, PyTuple>> {
        if let Ok(one) = query.extract::<Vec<String>>() {
            return hits_1d(py, py.detach(|| self.inner.top_k(&one, k)));
        }
        let many: Vec<Vec<String>> = query.extract()?;
        let width = k.min(self.inner.len());
        hits_2d(
            py,
            py.detach(|| self.inner.top_k_batch(&many, k)),
            width,
            f64::NAN,
        )
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("BM25(n_docs={})", self.inner.len())
    }
}

/// Exact top-k cosine similarity search over dense vectors (brute force, parallel).
///
/// Args:
///     embeddings: 2-D array ``(n, dim)``; cast to float32.
#[pyclass(name = "CosineIndex", module = "kanok._kanok", subclass)]
struct PyCosineIndex {
    inner: CosineIndex,
}

#[pymethods]
impl PyCosineIndex {
    #[new]
    fn new(py: Python<'_>, embeddings: PyArrayLike2<'_, f32, AllowTypeChange>) -> PyResult<Self> {
        let view = embeddings.as_array();
        let inner = py
            .detach(|| CosineIndex::from_array(view))
            .map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Appends rows; their ids continue from ``len(index)``.
    fn add(
        &mut self,
        py: Python<'_>,
        embeddings: PyArrayLike2<'_, f32, AllowTypeChange>,
    ) -> PyResult<()> {
        let view = embeddings.as_array();
        let inner = &mut self.inner;
        py.detach(|| inner.add(view)).map_err(value_error)
    }

    /// The ``k`` most similar vectors: ``(indices, cosine similarities)``, best first.
    ///
    /// A 1-D query gives 1-D arrays; a 2-D batch gives ``(n_queries, min(k, len))`` arrays.
    fn search<'py>(
        &self,
        py: Python<'py>,
        queries: PyArrayLikeDyn<'py, f32, AllowTypeChange>,
        k: usize,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let inner = &self.inner;
        match Queries::from_view(queries.as_array())? {
            Queries::One(q) => hits_1d(py, py.detach(|| inner.search(q, k)).map_err(value_error)?),
            Queries::Many(qs) => {
                let hits = py
                    .detach(|| inner.search_batch(qs, k))
                    .map_err(value_error)?;
                hits_2d(py, hits, k.min(inner.len()), f32::NAN)
            }
        }
    }

    /// Vector length.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "CosineIndex(n={}, dim={})",
            self.inner.len(),
            self.inner.dim()
        )
    }
}

/// HNSW approximate nearest-neighbor search.
///
/// Args:
///     dim: vector length.
///     m: links per node (layer 0 gets ``2 * m``). Default 16.
///     ef_construction: candidate list size while building. Default 200.
///     seed: seed for layer assignment, for reproducible builds. Default 42.
///     metric: ``"cosine"`` (default; scores are similarities, higher is better) or
///         ``"euclidean"`` (scores are distances, lower is better).
#[pyclass(name = "HNSW", module = "kanok._kanok")]
struct PyHnsw {
    inner: Hnsw,
}

#[pymethods]
impl PyHnsw {
    #[new]
    #[pyo3(signature = (dim, m = 16, ef_construction = 200, seed = 42, metric = "cosine"))]
    fn new(
        dim: usize,
        m: usize,
        ef_construction: usize,
        seed: u64,
        metric: &str,
    ) -> PyResult<Self> {
        let inner = Hnsw::builder()
            .m(m)
            .ef_construction(ef_construction)
            .seed(seed)
            .metric(manifold::metric(metric)?)
            .build(dim)
            .map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Inserts rows; their ids continue from ``len(index)``.
    ///
    /// ``parallel=True`` uses all cores. The result doesn't depend on how many, but
    /// the graph differs slightly from the one ``parallel=False`` builds.
    #[pyo3(signature = (embeddings, parallel = false))]
    fn add(
        &mut self,
        py: Python<'_>,
        embeddings: PyArrayLike2<'_, f32, AllowTypeChange>,
        parallel: bool,
    ) -> PyResult<()> {
        let view = embeddings.as_array();
        let inner = &mut self.inner;
        py.detach(|| {
            if parallel {
                inner.add_parallel(view)
            } else {
                inner.add(view)
            }
        })
        .map_err(value_error)
    }

    /// Approximate ``k`` nearest neighbors: ``(indices, scores)``, best first.
    /// Scores are cosine similarities, or distances with ``metric="euclidean"``.
    ///
    /// ``ef`` (raised to at least ``k``) trades speed for recall. A 2-D batch gives
    /// ``(n_queries, min(k, len))`` arrays; missing hits are ``-1`` / ``NaN``.
    #[pyo3(signature = (queries, k, ef = 50))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        queries: PyArrayLikeDyn<'py, f32, AllowTypeChange>,
        k: usize,
        ef: usize,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let inner = &self.inner;
        match Queries::from_view(queries.as_array())? {
            Queries::One(q) => hits_1d(
                py,
                py.detach(|| inner.search(q, k, ef)).map_err(value_error)?,
            ),
            Queries::Many(qs) => {
                let hits = py
                    .detach(|| inner.search_batch(qs, k, ef))
                    .map_err(value_error)?;
                hits_2d(py, hits, k.min(inner.len()), f32::NAN)
            }
        }
    }

    /// Vector length.
    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("HNSW(n={}, dim={})", self.inner.len(), self.inner.dim())
    }
}

#[pymodule]
fn _kanok(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyBm25>()?;
    m.add_class::<PyCosineIndex>()?;
    m.add_class::<PyHnsw>()?;
    m.add_function(wrap_pyfunction!(linear_model::linear_regression_fit, m)?)?;
    m.add_function(wrap_pyfunction!(linear_model::ridge_fit, m)?)?;
    m.add_function(wrap_pyfunction!(linear_model::lasso_fit, m)?)?;
    m.add_function(wrap_pyfunction!(linear_model::logistic_regression_fit, m)?)?;
    m.add_class::<bayes_opt::PyBayesOpt>()?;
    m.add_class::<cluster::PyKMeansModel>()?;
    m.add_function(wrap_pyfunction!(cluster::kmeans_fit, m)?)?;
    m.add_function(wrap_pyfunction!(decomposition::pca_fit, m)?)?;
    m.add_function(wrap_pyfunction!(manifold::tsne_fit, m)?)?;
    m.add_function(wrap_pyfunction!(manifold::tsne_objective, m)?)?;
    m.add_class::<manifold::PyUmapModel>()?;
    m.add_function(wrap_pyfunction!(manifold::umap_fit, m)?)?;
    m.add_class::<random_projection::PyRandomProjection>()?;
    m.add_function(wrap_pyfunction!(
        random_projection::random_projection_fit,
        m
    )?)?;
    m.add_class::<gaussian_process::PyGprModel>()?;
    m.add_function(wrap_pyfunction!(gaussian_process::gpr_fit, m)?)?;
    m.add_class::<svm::PySvcModel>()?;
    m.add_function(wrap_pyfunction!(svm::svc_fit, m)?)?;
    m.add_class::<svm::PySvrModel>()?;
    m.add_function(wrap_pyfunction!(svm::svr_fit, m)?)?;
    m.add_class::<tree::PyTree>()?;
    m.add_function(wrap_pyfunction!(tree::tree_regressor_fit, m)?)?;
    m.add_function(wrap_pyfunction!(tree::tree_classifier_fit, m)?)?;
    m.add_class::<ensemble::PyForest>()?;
    m.add_function(wrap_pyfunction!(ensemble::forest_regressor_fit, m)?)?;
    m.add_function(wrap_pyfunction!(ensemble::forest_classifier_fit, m)?)?;
    m.add_class::<ensemble::PyGradientBoosting>()?;
    m.add_function(wrap_pyfunction!(ensemble::gb_regressor_fit, m)?)?;
    m.add_function(wrap_pyfunction!(ensemble::gb_classifier_fit, m)?)?;
    m.add_class::<lightgbm::PyLgbmModel>()?;
    m.add_function(wrap_pyfunction!(lightgbm::lgbm_regressor_fit, m)?)?;
    m.add_function(wrap_pyfunction!(lightgbm::lgbm_classifier_fit, m)?)?;
    m.add_class::<xgboost::PyXgbModel>()?;
    m.add_function(wrap_pyfunction!(xgboost::xgb_regressor_fit, m)?)?;
    m.add_function(wrap_pyfunction!(xgboost::xgb_classifier_fit, m)?)?;
    Ok(())
}
