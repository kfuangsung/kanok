//! Growing a tree depth-first (scikit-learn's `DepthFirstTreeBuilder`).
//!
//! An explicit stack replaces recursion: deep trees can't overflow the call
//! stack, and pushing the right child before the left numbers the nodes in
//! the same order as scikit-learn, so fitted trees can be compared node by node.

use ndarray::{Array2, ArrayView2};

use super::criterion::Criterion;
use super::model::{Node, Tree};
use super::splitter::Splitter;

/// Tree-growing limits, already validated and resolved against the data.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub max_depth: usize,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub max_features: usize,
    pub min_impurity_decrease: f64,
}

/// A node waiting to be built: `samples[start..end]`.
struct Pending {
    start: usize,
    end: usize,
    depth: usize,
    /// Parent id and whether this node is its left child.
    parent: Option<(usize, bool)>,
    /// Computed by the parent's split (`NaN` for the root, computed on arrival).
    impurity: f64,
    /// Features already known to be constant here (constant in the parent).
    constant: Vec<bool>,
}

/// Grows a tree on the samples with non-zero weight.
///
/// `xt` is X transposed (`features × samples`, contiguous rows); `w` holds one
/// weight per sample; `crit` is a fresh criterion over the same targets.
pub(crate) fn grow<C: Criterion>(
    xt: ArrayView2<f32>,
    w: &[f64],
    mut crit: C,
    limits: Limits,
    seed: u64,
    parallel: bool,
) -> Tree {
    let (n_features, n) = xt.dim();
    // Zero-weight samples take no part, as in scikit-learn (they are not
    // counted in `n_samples` either; bootstrap leaves many such samples).
    let mut samples: Vec<u32> = (0..n as u32).filter(|&i| w[i as usize] != 0.).collect();
    let weighted_n_samples: f64 = w.iter().sum();
    let mut splitter = Splitter::new(
        xt,
        limits.min_samples_leaf,
        limits.max_features,
        weighted_n_samples,
        parallel,
        seed,
    );

    let n_outputs = crit.n_outputs();
    let mut nodes: Vec<Node> = Vec::new();
    let mut values: Vec<f64> = Vec::new();
    let mut depth_seen = 0;
    let mut stack = vec![Pending {
        start: 0,
        end: samples.len(),
        depth: 0,
        parent: None,
        impurity: f64::NAN,
        constant: vec![false; n_features],
    }];

    while let Some(mut node) = stack.pop() {
        let node_samples = &mut samples[node.start..node.end];
        let n_node = node_samples.len();
        crit.init(node_samples);
        if node.parent.is_none() {
            node.impurity = crit.node_impurity();
        }

        let mut split = None;
        let is_leaf = node.depth >= limits.max_depth
            || n_node < limits.min_samples_split
            || n_node < 2 * limits.min_samples_leaf
            || node.impurity <= f64::EPSILON;
        if !is_leaf {
            split = splitter
                .split(node_samples, &mut crit, node.impurity, &mut node.constant)
                .filter(|s| s.improvement + f64::EPSILON >= limits.min_impurity_decrease);
        }

        let id = nodes.len();
        if let Some((parent, is_left)) = node.parent {
            let children = nodes[parent].children.get_or_insert((0, 0));
            if is_left {
                children.0 = id;
            } else {
                children.1 = id;
            }
        }
        nodes.push(Node {
            children: None,
            feature: split.map_or(0, |s| s.feature),
            threshold: split.map_or(0., |s| s.threshold),
            impurity: node.impurity,
            n_samples: n_node,
            weighted_n_samples: crit.weighted_n_node(),
        });
        let row = values.len();
        values.resize(row + n_outputs, 0.);
        crit.node_value(&mut values[row..]);
        depth_seen = depth_seen.max(node.depth);

        if let Some(s) = split {
            let mid = node.start + s.pos;
            // Right first, so the left child is popped (and numbered) next.
            stack.push(Pending {
                start: mid,
                end: node.end,
                depth: node.depth + 1,
                parent: Some((id, false)),
                impurity: s.impurity_right,
                constant: node.constant.clone(),
            });
            stack.push(Pending {
                start: node.start,
                end: mid,
                depth: node.depth + 1,
                parent: Some((id, true)),
                impurity: s.impurity_left,
                constant: node.constant,
            });
        }
    }

    let node_count = nodes.len();
    Tree {
        nodes,
        values: Array2::from_shape_vec((node_count, n_outputs), values).expect("one row per node"),
        n_features,
        depth: depth_seen,
    }
}
