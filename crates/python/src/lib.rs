//! Python bindings for kanok-core (`import kanok`).
//!
//! Heavy work runs with the GIL released (`py.detach`), so other Python
//! threads keep running while Rust (and rayon) does the search.

use kanok_core::retrieval::Bm25;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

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

#[pymodule]
fn _kanok(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyBm25>()?;
    Ok(())
}
