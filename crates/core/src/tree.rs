//! Decision trees (CART), the same algorithm as scikit-learn's
//! `DecisionTreeClassifier` / `DecisionTreeRegressor` with `splitter="best"`.
//!
//! A tree splits the data in two again and again, each time on the feature and
//! threshold that most reduce the impurity of the target (Gini or entropy of
//! the classes, or variance of a numeric target), until a stopping rule
//! applies. Each leaf predicts the mean target or the class proportions of the
//! training samples that reach it.
//!
//! Features are `f32`, as in scikit-learn, so the same data gives the same
//! thresholds. Pieces:
//!
//! | Module | Role |
//! |---|---|
//! | `criterion` | impurity statistics, updated incrementally while scanning |
//! | `splitter` | best split of one node (rayon over features for big nodes) |
//! | `builder` | depth-first growth with the stopping rules |
//! | `model` | the fitted [`Tree`]: prediction, importances |

mod builder;
mod criterion;
mod model;
mod splitter;

use ndarray::{ArrayView1, ArrayView2};

pub use criterion::ClassCriterion;
pub use model::{Node, Tree};

pub(crate) use model::argmax_rows;

use crate::KanokError;
use crate::validate::{Real, check_non_negative, check_sample_weight};
use builder::{Limits, grow};
use criterion::{Classification, SquaredError};

/// How many features to consider when looking for each split.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MaxFeatures {
    /// Every feature (scikit-learn's `None`).
    #[default]
    All,
    /// `max(1, ⌊√d⌋)`.
    Sqrt,
    /// `max(1, ⌊log₂ d⌋)`.
    Log2,
    /// Exactly this many, `1..=d`.
    Count(usize),
    /// `max(1, ⌊fraction · d⌋)`, fraction in `(0, 1]`.
    Fraction(f64),
}

impl MaxFeatures {
    pub(crate) fn resolve(self, d: usize) -> Result<usize, KanokError> {
        let k = match self {
            Self::All => d,
            Self::Sqrt => ((d as f64).sqrt() as usize).max(1),
            Self::Log2 => ((d as f64).log2() as usize).max(1),
            Self::Count(k) if (1..=d).contains(&k) => k,
            Self::Fraction(f) if f > 0. && f <= 1. => ((f * d as f64) as usize).max(1),
            other => {
                return Err(KanokError::InvalidParameter(format!(
                    "max_features {other:?} is out of range for {d} features"
                )));
            }
        };
        Ok(k)
    }
}

/// Parameters shared by every tree-based model.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TreeParams {
    pub max_depth: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub max_features: MaxFeatures,
    pub min_impurity_decrease: f64,
    pub random_state: u64,
}

impl Default for TreeParams {
    fn default() -> Self {
        Self {
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: MaxFeatures::All,
            min_impurity_decrease: 0.,
            random_state: 0,
        }
    }
}

impl TreeParams {
    /// Validates the parameters and resolves them for `d` features.
    pub(crate) fn limits(&self, d: usize) -> Result<Limits, KanokError> {
        if self.max_depth == Some(0) {
            return Err(KanokError::InvalidParameter(
                "max_depth must be >= 1".into(),
            ));
        }
        if self.min_samples_split < 2 {
            return Err(KanokError::InvalidParameter(
                "min_samples_split must be >= 2".into(),
            ));
        }
        if self.min_samples_leaf < 1 {
            return Err(KanokError::InvalidParameter(
                "min_samples_leaf must be >= 1".into(),
            ));
        }
        check_non_negative("min_impurity_decrease", self.min_impurity_decrease)?;
        Ok(Limits {
            max_depth: self.max_depth.unwrap_or(usize::MAX),
            // A split needs room for two leaves.
            min_samples_split: self.min_samples_split.max(2 * self.min_samples_leaf),
            min_samples_leaf: self.min_samples_leaf,
            max_features: self.max_features.resolve(d)?,
            min_impurity_decrease: self.min_impurity_decrease,
        })
    }
}

/// Builder methods for the tree parameters, shared by the trees and the
/// ensembles: `tree_param_setters!(params)` for a struct whose `params` field
/// is a `TreeParams` (or `forest.tree` for a nested one).
macro_rules! tree_param_setters {
    ($($field:ident).+) => {
        /// Maximum depth (`None`, the default, grows until the leaves are pure).
        pub fn max_depth(mut self, max_depth: Option<usize>) -> Self {
            self.$($field).+.max_depth = max_depth;
            self
        }

        /// Fewest samples a node needs to be split (default 2).
        pub fn min_samples_split(mut self, n: usize) -> Self {
            self.$($field).+.min_samples_split = n;
            self
        }

        /// Fewest samples each leaf must keep (default 1).
        pub fn min_samples_leaf(mut self, n: usize) -> Self {
            self.$($field).+.min_samples_leaf = n;
            self
        }

        /// How many features each split considers.
        pub fn max_features(mut self, max_features: $crate::tree::MaxFeatures) -> Self {
            self.$($field).+.max_features = max_features;
            self
        }

        /// Split only if the weighted impurity decrease is at least this (default 0).
        pub fn min_impurity_decrease(mut self, value: f64) -> Self {
            self.$($field).+.min_impurity_decrease = value;
            self
        }

        /// Seed for the random choices (default 0).
        pub fn random_state(mut self, seed: u64) -> Self {
            self.$($field).+.random_state = seed;
            self
        }
    };
}
pub(crate) use tree_param_setters;

/// Checks X and the sample weights, and returns X transposed
/// (`features × samples`) plus one weight per sample.
pub(crate) fn prepare<T: Real>(
    x: ArrayView2<f32>,
    y: ArrayView1<T>,
    sample_weight: Option<ArrayView1<f64>>,
) -> Result<(ndarray::Array2<f32>, Vec<f64>), KanokError> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(KanokError::InvalidInput(format!(
            "X must have samples and features, got shape {:?}",
            x.dim()
        )));
    }
    if x.nrows() != y.len() {
        return Err(KanokError::InvalidInput(format!(
            "X has {} samples but y has {}",
            x.nrows(),
            y.len()
        )));
    }
    if !(x.iter().all(|v| v.is_finite()) && y.iter().all(|v| v.finite())) {
        return Err(KanokError::InvalidInput(
            "X and y must not contain NaN or infinity".into(),
        ));
    }
    let w = match sample_weight {
        Some(w) => {
            check_sample_weight(w, x.nrows())?;
            w.to_vec()
        }
        None => vec![1.; x.nrows()],
    };
    Ok((x.t().as_standard_layout().into_owned(), w))
}

/// Regression tree minimizing squared error.
#[derive(Debug, Clone, Default)]
pub struct DecisionTreeRegressor {
    params: TreeParams,
}

impl DecisionTreeRegressor {
    pub fn new() -> Self {
        Self::default()
    }

    tree_param_setters!(params);

    pub fn fit(&self, x: ArrayView2<f32>, y: ArrayView1<f64>) -> Result<Tree, KanokError> {
        self.fit_weighted(x, y, None)
    }

    pub fn fit_weighted(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<f64>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<Tree, KanokError> {
        let (xt, w) = prepare(x, y, sample_weight)?;
        let y = y.to_vec();
        fit_regression(xt.view(), &y, &w, &self.params, true)
    }
}

/// Fits a regression tree on prepared data (`xt` is X transposed).
pub(crate) fn fit_regression(
    xt: ArrayView2<f32>,
    y: &[f64],
    w: &[f64],
    params: &TreeParams,
    parallel: bool,
) -> Result<Tree, KanokError> {
    let limits = params.limits(xt.nrows())?;
    Ok(grow(
        xt,
        w,
        SquaredError::new(y, w),
        limits,
        params.random_state,
        parallel,
    ))
}

/// Classification tree; classes are `0..n_classes`.
#[derive(Debug, Clone, Default)]
pub struct DecisionTreeClassifier {
    criterion: ClassCriterion,
    params: TreeParams,
}

impl DecisionTreeClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    /// Gini (default) or entropy.
    pub fn criterion(mut self, criterion: ClassCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    tree_param_setters!(params);

    /// Fits on class labels `0..K`; `K` is the largest label plus one. The
    /// fitted tree's values are class probabilities, one column per class.
    pub fn fit(&self, x: ArrayView2<f32>, y: ArrayView1<u32>) -> Result<Tree, KanokError> {
        self.fit_weighted(x, y, None)
    }

    pub fn fit_weighted(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<u32>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<Tree, KanokError> {
        let (xt, w) = prepare(x, y.mapv(f64::from).view(), sample_weight)?;
        let n_classes = y.iter().max().map_or(0, |&m| m as usize + 1);
        let y = y.to_vec();
        fit_classification(
            xt.view(),
            &y,
            n_classes,
            &w,
            self.criterion,
            &self.params,
            true,
        )
    }
}

/// Fits a classification tree on prepared data (`xt` is X transposed).
pub(crate) fn fit_classification(
    xt: ArrayView2<f32>,
    y: &[u32],
    n_classes: usize,
    w: &[f64],
    criterion: ClassCriterion,
    params: &TreeParams,
    parallel: bool,
) -> Result<Tree, KanokError> {
    let limits = params.limits(xt.nrows())?;
    Ok(grow(
        xt,
        w,
        Classification::new(criterion, y, w, n_classes),
        limits,
        params.random_state,
        parallel,
    ))
}

#[cfg(test)]
mod tests;
