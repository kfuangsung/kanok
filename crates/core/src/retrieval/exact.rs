//! Exact scoring of part of the stored rows.

use std::ops::Range;

use ndarray::ArrayView2;

use super::topk::TopK;
use super::vector::{dot, sq_l2};
use crate::Metric;

/// The best `k` of the rows in `ranges` as `(row, score)`, best first; ties go to the
/// lower row. Another search (such as one on a GPU) chose the ranges.
///
/// With [`Metric::Cosine`] the score is the dot product, so `query` and the rows must
/// be unit vectors. With [`Metric::Euclidean`] it is the distance.
///
/// # Panics
/// If `data` isn't in row-major order, `query` has another length than its rows, or a
/// range ends past them.
pub fn best_in(
    metric: Metric,
    data: ArrayView2<f32>,
    query: &[f32],
    ranges: impl IntoIterator<Item = Range<usize>>,
    k: usize,
) -> Vec<(usize, f32)> {
    let (n, d) = data.dim();
    assert_eq!(query.len(), d, "query length");
    let values = data.to_slice().expect("row-major data");
    let mut top = TopK::new(k);
    for range in ranges {
        assert!(range.end <= n, "rows {range:?} of {n}");
        for i in range {
            let row = &values[i * d..(i + 1) * d];
            top.push(
                i,
                match metric {
                    Metric::Cosine => dot(query, row),
                    Metric::Euclidean => -sq_l2(query, row),
                },
            );
        }
    }
    let mut hits = top.into_sorted_vec();
    if metric == Metric::Euclidean {
        hits.iter_mut().for_each(|h| h.1 = (-h.1).sqrt());
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn scores_only_the_given_rows() {
        let data = array![[1., 0.], [0., 1.], [0.6, 0.8], [0.6, 0.8]];
        let hits = best_in(Metric::Cosine, data.view(), &[0., 1.], [0..1, 2..4], 2);
        assert_eq!(hits, vec![(2, 0.8), (3, 0.8)]);
        let hits = best_in(
            Metric::Euclidean,
            data.view(),
            &[1., 0.],
            std::iter::once(0..2),
            5,
        );
        assert_eq!(hits, vec![(0, 0.), (1, 2f32.sqrt())]);
        assert!(best_in(Metric::Cosine, data.view(), &[0., 1.], [], 2).is_empty());
    }
}
