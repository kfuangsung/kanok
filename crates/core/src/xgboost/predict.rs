//! Predictions of fitted trees.

use ndarray::{ArrayView2, Axis};
use rayon::prelude::*;

use super::Node;

/// Rows that go through all the trees together.
const ROWS: usize = 64;

/// Adds each tree's prediction to `out` (`rows × columns`); tree `t` belongs to column
/// `t % columns`.
pub(super) fn add(trees: &[Vec<Node>], x: ArrayView2<f32>, columns: usize, out: &mut [f32]) {
    out.par_chunks_mut(ROWS * columns)
        .zip(x.axis_chunks_iter(Axis(0), ROWS))
        .for_each(|(out, x)| {
            for (t, tree) in trees.iter().enumerate() {
                for (row, out) in x.rows().into_iter().zip(out.chunks_mut(columns)) {
                    let mut node = &tree[0];
                    while let Some(left) = node.left {
                        let v = row[node.feature as usize];
                        let goes_left = if v.is_nan() {
                            node.default_left
                        } else {
                            v < node.threshold
                        };
                        node = &tree[left as usize + usize::from(!goes_left)];
                    }
                    out[t % columns] += node.value;
                }
            }
        });
}
