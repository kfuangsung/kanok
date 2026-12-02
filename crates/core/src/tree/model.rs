//! The fitted tree: a flat arena of nodes.
//!
//! A tree is often written as `enum Node { Leaf(..), Split { left: Box<Node>, right: Box<Node> } }`.
//! Here nodes live in one `Vec` and refer to their children by index instead.
//! That sidesteps ownership puzzles (a node never owns its children, so
//! building and editing the tree needs no `Box` juggling), keeps nodes
//! contiguous in memory for fast prediction, and gives every node a stable id,
//! numbered in the same depth-first order as scikit-learn's `tree_` arrays.

use ndarray::{Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::KanokError;
use crate::validate::check_features;

/// One node of a fitted tree.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// `(left, right)` child ids, or `None` for a leaf.
    pub children: Option<(usize, usize)>,
    /// Feature tested by a split node (`x[feature] <= threshold` goes left); 0 for leaves.
    pub feature: usize,
    /// Split threshold; 0 for leaves.
    pub threshold: f64,
    /// Impurity of the training samples that reached this node.
    pub impurity: f64,
    /// Number of training samples (with non-zero weight) that reached this node.
    pub n_samples: usize,
    /// Their total sample weight.
    pub weighted_n_samples: f64,
}

/// A fitted decision tree.
///
/// Each node stores a value row: for regression the mean target (one column),
/// for classification the class proportions (one column per class).
#[derive(Debug, Clone, PartialEq)]
pub struct Tree {
    pub(crate) nodes: Vec<Node>,
    /// `node_count × n_outputs`.
    pub(crate) values: Array2<f64>,
    pub(crate) n_features: usize,
    pub(crate) depth: usize,
}

/// Below this many rows prediction stays on one thread.
const PARALLEL_ROWS: usize = 4096;

impl Tree {
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Value of every node, `node_count × n_outputs`.
    pub fn values(&self) -> ArrayView2<'_, f64> {
        self.values.view()
    }

    /// Leaf values can be rewritten after growing (gradient boosting's line search).
    pub(crate) fn values_mut(&mut self) -> ndarray::ArrayViewMut2<'_, f64> {
        self.values.view_mut()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Columns of [`Tree::values`]: 1 for regression, the number of classes otherwise.
    pub fn n_outputs(&self) -> usize {
        self.values.ncols()
    }

    /// Length of the longest root-to-leaf path (a single leaf has depth 0).
    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn n_leaves(&self) -> usize {
        self.nodes.iter().filter(|n| n.children.is_none()).count()
    }

    /// Id of the leaf each row of `x` falls into.
    pub fn apply(&self, x: ArrayView2<f32>) -> Result<Array1<usize>, KanokError> {
        check_features(x, self.n_features)?;
        Ok(self.apply_unchecked(x))
    }

    pub(crate) fn apply_unchecked(&self, x: ArrayView2<f32>) -> Array1<usize> {
        let leaf = |row: ndarray::ArrayView1<f32>| {
            let mut id = 0;
            while let Some((left, right)) = self.nodes[id].children {
                let node = &self.nodes[id];
                id = if f64::from(row[node.feature]) <= node.threshold {
                    left
                } else {
                    right
                };
            }
            id
        };
        if x.nrows() >= PARALLEL_ROWS {
            x.axis_iter(Axis(0))
                .into_par_iter()
                .map(leaf)
                .collect::<Vec<_>>()
                .into()
        } else {
            x.axis_iter(Axis(0)).map(leaf).collect()
        }
    }

    /// The leaf value for each row of `x`: `n × n_outputs` (the prediction for
    /// regression, class probabilities for classification).
    pub fn predict(&self, x: ArrayView2<f32>) -> Result<Array2<f64>, KanokError> {
        check_features(x, self.n_features)?;
        Ok(self.predict_unchecked(x))
    }

    pub(crate) fn predict_unchecked(&self, x: ArrayView2<f32>) -> Array2<f64> {
        let leaves = self.apply_unchecked(x);
        let mut out = Array2::zeros((x.nrows(), self.n_outputs()));
        for (mut row, &leaf) in out.rows_mut().into_iter().zip(&leaves) {
            row.assign(&self.values.row(leaf));
        }
        out
    }

    /// The most probable class of each row (classification trees): the first
    /// column with the largest value, as `numpy.argmax` picks.
    pub fn predict_class(&self, x: ArrayView2<f32>) -> Result<Array1<usize>, KanokError> {
        Ok(argmax_rows(self.predict(x)?.view()))
    }

    /// Impurity-based feature importances (mean decrease in impurity), summing to 1.
    ///
    /// Each split credits its feature with the weighted impurity decrease it
    /// achieved. All zeros if the tree is a single leaf.
    pub fn feature_importances(&self) -> Array1<f64> {
        let imp = self.raw_feature_importances();
        let total = imp.sum();
        if total > 0. { imp / total } else { imp }
    }

    /// The impurity decreases per feature as a fraction of the root's weight,
    /// before normalizing to sum 1 (scikit-learn's `normalize=False`).
    pub(crate) fn raw_feature_importances(&self) -> Array1<f64> {
        let mut imp = Array1::<f64>::zeros(self.n_features);
        for node in &self.nodes {
            if let Some((l, r)) = node.children {
                let (l, r) = (&self.nodes[l], &self.nodes[r]);
                imp[node.feature] += node.weighted_n_samples * node.impurity
                    - l.weighted_n_samples * l.impurity
                    - r.weighted_n_samples * r.impurity;
            }
        }
        imp / self.nodes[0].weighted_n_samples
    }
}

pub(crate) fn argmax_rows(p: ArrayView2<f64>) -> Array1<usize> {
    p.rows()
        .into_iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .fold((0, f64::NEG_INFINITY), |best, (i, &v)| {
                    if v > best.1 { (i, v) } else { best }
                })
                .0
        })
        .collect()
}
