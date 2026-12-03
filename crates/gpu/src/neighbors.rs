//! Nearest neighbors of every row.

use kanok_core::Metric;
use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::{FlatIndex, GpuError};

/// The `k` nearest rows of each row (itself included), closest first.
///
/// Distances are compared in single precision, after centering.
pub fn knn(x: ArrayView2<f64>, k: usize, metric: Metric) -> Result<Array2<u32>, GpuError> {
    let (n, d) = x.dim();
    if n == 0 || d == 0 {
        return Err(GpuError::InvalidInput(format!(
            "X must have samples and features, got shape {:?}",
            x.dim()
        )));
    }
    if k == 0 || k > n || u32::try_from(n).is_err() {
        return Err(GpuError::InvalidInput(format!(
            "k must be in 1..={n} (the number of rows), got {k}"
        )));
    }
    let mut rows = x.as_standard_layout().into_owned();
    if metric == Metric::Cosine {
        // The nearest unit vectors are the most similar ones, and distances between close
        // ones keep more digits than products near 1.
        rows.axis_iter_mut(Axis(0))
            .into_par_iter()
            .for_each(|mut row| {
                let length = row.dot(&row).sqrt();
                if length > 0. {
                    row /= length;
                }
            });
    }
    let mean = rows.mean_axis(Axis(0)).expect("n > 0");
    rows.axis_iter_mut(Axis(0))
        .into_par_iter()
        .for_each(|mut row| row -= &mean);
    let rows = rows.mapv(|v| v as f32);
    let mut index = FlatIndex::new(d, Metric::Euclidean)?;
    index.add(rows.view())?;
    let hits = index.search_batch(rows.view(), k)?;
    let ids = hits.iter().flatten().map(|h| h.0 as u32).collect();
    Ok(Array2::from_shape_vec((n, k), ids).expect("k hits per row"))
}
