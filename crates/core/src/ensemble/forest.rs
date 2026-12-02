//! Random forests: many decision trees, each grown on a bootstrap sample of
//! the data and choosing each split among a random subset of the features.
//! Averaging trees that make different mistakes cancels much of their
//! variance (Breiman, 2001).
//!
//! Follows scikit-learn's `RandomForestClassifier` / `RandomForestRegressor`
//! (1.9): a bootstrap sample is passed to each tree as integer sample weights
//! (how many times each row was drawn), rows are drawn with probability
//! proportional to `sample_weight` when one is given, and predictions average
//! the trees' leaf values (class probabilities for classification). The random
//! streams differ from scikit-learn's, so forests agree statistically, not tree
//! by tree.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

use crate::KanokError;
use crate::rng::Rng;
use crate::tree::{
    ClassCriterion, MaxFeatures, Tree, TreeParams, argmax_rows, fit_classification, fit_regression,
    prepare, tree_param_setters,
};
use crate::validate::check_features;

/// Bootstrap sample size per tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaxSamples {
    /// Draw this many rows (`>= 1`).
    Count(usize),
    /// Draw `max(1, ⌊fraction · n⌋)` rows, fraction in `(0, 1]`; with sample
    /// weights, a fraction of their sum (as in scikit-learn 1.9).
    Fraction(f64),
}

/// Options shared by both forests.
#[derive(Debug, Clone, PartialEq)]
struct ForestParams {
    n_estimators: usize,
    bootstrap: bool,
    max_samples: Option<MaxSamples>,
    tree: TreeParams,
}

impl ForestParams {
    fn new(max_features: MaxFeatures) -> Self {
        Self {
            n_estimators: 100,
            bootstrap: true,
            max_samples: None,
            tree: TreeParams {
                max_features,
                ..TreeParams::default()
            },
        }
    }

    /// Validates everything up front, and returns the bootstrap size.
    fn check(&self, d: usize, w: &[f64], weighted: bool) -> Result<usize, KanokError> {
        if self.n_estimators == 0 {
            return Err(KanokError::InvalidParameter(
                "n_estimators must be >= 1".into(),
            ));
        }
        self.tree.limits(d)?;
        let n = w.len();
        match (self.bootstrap, self.max_samples) {
            (false, Some(_)) => Err(KanokError::InvalidParameter(
                "max_samples needs bootstrap=true".into(),
            )),
            (_, None) => Ok(n),
            (_, Some(MaxSamples::Count(k))) if k >= 1 => Ok(k),
            (_, Some(MaxSamples::Fraction(f))) if f > 0. && f <= 1. => {
                let total = if weighted { w.iter().sum() } else { n as f64 };
                Ok(((f * total) as usize).max(1))
            }
            (_, Some(other)) => Err(KanokError::InvalidParameter(format!(
                "max_samples {other:?} is out of range"
            ))),
        }
    }

    /// Grows the trees in parallel. `fit_one(weights, params)` fits one tree.
    fn grow<F>(
        &self,
        w: &[f64],
        weighted: bool,
        n_draws: usize,
        fit_one: F,
    ) -> Result<Vec<Tree>, KanokError>
    where
        F: Fn(&[f64], &TreeParams) -> Result<Tree, KanokError> + Sync,
    {
        // One seed per tree, drawn up front, so the result doesn't depend on
        // which thread builds which tree.
        let mut rng = Rng::new(self.tree.random_state);
        let seeds: Vec<u64> = (0..self.n_estimators).map(|_| rng.next_u64()).collect();
        let cumulative: Option<Vec<f64>> = (self.bootstrap && weighted).then(|| {
            w.iter()
                .scan(0., |acc, &v| {
                    *acc += v;
                    Some(*acc)
                })
                .collect()
        });
        seeds
            .par_iter()
            .map(|&seed| {
                let mut rng = Rng::new(seed);
                let counts;
                let tree_w = if self.bootstrap {
                    counts = bootstrap_counts(&mut rng, w.len(), n_draws, cumulative.as_deref());
                    &counts
                } else {
                    w
                };
                let params = TreeParams {
                    random_state: rng.next_u64(),
                    ..self.tree.clone()
                };
                fit_one(tree_w, &params)
            })
            .collect()
    }
}

/// How many times each of the `n` rows is drawn in `n_draws` draws with
/// replacement: uniformly, or proportionally to the weights given as their
/// running total (`cumulative`).
fn bootstrap_counts(
    rng: &mut Rng,
    n: usize,
    n_draws: usize,
    cumulative: Option<&[f64]>,
) -> Vec<f64> {
    let mut counts = vec![0.; n];
    for _ in 0..n_draws {
        let i = match cumulative {
            None => rng.below(n),
            Some(cum) => {
                let u = rng.next_f64() * cum[n - 1];
                cum.partition_point(|&c| c <= u).min(n - 1)
            }
        };
        counts[i] += 1.;
    }
    counts
}

macro_rules! forest_setters {
    () => {
        /// Number of trees (default 100).
        pub fn n_estimators(mut self, n: usize) -> Self {
            self.forest.n_estimators = n;
            self
        }

        /// Grow each tree on a bootstrap sample (default true); otherwise on all rows.
        pub fn bootstrap(mut self, bootstrap: bool) -> Self {
            self.forest.bootstrap = bootstrap;
            self
        }

        /// Bootstrap sample size (default: as many rows as the data).
        pub fn max_samples(mut self, max_samples: Option<MaxSamples>) -> Self {
            self.forest.max_samples = max_samples;
            self
        }
    };
}

/// Random forest for regression: the average of squared-error trees.
#[derive(Debug, Clone)]
pub struct RandomForestRegressor {
    forest: ForestParams,
}

impl Default for RandomForestRegressor {
    /// 100 trees, every feature considered at each split (scikit-learn's default).
    fn default() -> Self {
        Self {
            forest: ForestParams::new(MaxFeatures::All),
        }
    }
}

impl RandomForestRegressor {
    pub fn new() -> Self {
        Self::default()
    }

    forest_setters!();
    tree_param_setters!(forest.tree);

    pub fn fit(&self, x: ArrayView2<f32>, y: ArrayView1<f64>) -> Result<Forest, KanokError> {
        self.fit_weighted(x, y, None)
    }

    pub fn fit_weighted(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<f64>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<Forest, KanokError> {
        let (xt, w) = prepare(x, y, sample_weight)?;
        let weighted = sample_weight.is_some();
        let n_draws = self.forest.check(x.ncols(), &w, weighted)?;
        let y = y.to_vec();
        let trees = self.forest.grow(&w, weighted, n_draws, |tw, p| {
            fit_regression(xt.view(), &y, tw, p, false)
        })?;
        Ok(Forest {
            trees,
            n_features: x.ncols(),
        })
    }
}

/// Random forest for classification: averages the trees' class probabilities.
#[derive(Debug, Clone)]
pub struct RandomForestClassifier {
    criterion: ClassCriterion,
    forest: ForestParams,
}

impl Default for RandomForestClassifier {
    /// 100 Gini trees, `√d` features per split (scikit-learn's default).
    fn default() -> Self {
        Self {
            criterion: ClassCriterion::Gini,
            forest: ForestParams::new(MaxFeatures::Sqrt),
        }
    }
}

impl RandomForestClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn criterion(mut self, criterion: ClassCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    forest_setters!();
    tree_param_setters!(forest.tree);

    /// Fits on class labels `0..K` (`K` = largest label + 1).
    pub fn fit(&self, x: ArrayView2<f32>, y: ArrayView1<u32>) -> Result<Forest, KanokError> {
        self.fit_weighted(x, y, None)
    }

    pub fn fit_weighted(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<u32>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<Forest, KanokError> {
        let (xt, w) = prepare(x, y.mapv(f64::from).view(), sample_weight)?;
        let weighted = sample_weight.is_some();
        let n_draws = self.forest.check(x.ncols(), &w, weighted)?;
        // Every tree knows every class, even one missing from its bootstrap sample.
        let n_classes = y.iter().max().map_or(0, |&m| m as usize + 1);
        let y = y.to_vec();
        let trees = self.forest.grow(&w, weighted, n_draws, |tw, p| {
            fit_classification(xt.view(), &y, n_classes, tw, self.criterion, p, false)
        })?;
        Ok(Forest {
            trees,
            n_features: x.ncols(),
        })
    }
}

/// A fitted forest.
#[derive(Debug, Clone, PartialEq)]
pub struct Forest {
    trees: Vec<Tree>,
    n_features: usize,
}

/// Rows per parallel prediction task.
const CHUNK_ROWS: usize = 512;

impl Forest {
    pub fn trees(&self) -> &[Tree] {
        &self.trees
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// The mean of the trees' leaf values, `n × n_outputs` (the prediction for
    /// regression, class probabilities for classification).
    ///
    /// Rows are split across threads and each row sums the trees in order, so
    /// the result is the same on any number of threads.
    pub fn predict(&self, x: ArrayView2<f32>) -> Result<Array2<f64>, KanokError> {
        check_features(x, self.n_features)?;
        let n_outputs = self.trees[0].n_outputs();
        let chunks: Vec<Array2<f64>> = x
            .axis_chunks_iter(Axis(0), CHUNK_ROWS)
            .into_par_iter()
            .map(|xc| {
                let mut acc = Array2::zeros((xc.nrows(), n_outputs));
                for tree in &self.trees {
                    acc += &tree.predict_unchecked(xc);
                }
                acc / self.trees.len() as f64
            })
            .collect();
        let views: Vec<_> = chunks.iter().map(|c| c.view()).collect();
        Ok(ndarray::concatenate(Axis(0), &views).expect("chunks share columns"))
    }

    /// The most probable class of each row (classification forests).
    pub fn predict_class(&self, x: ArrayView2<f32>) -> Result<Array1<usize>, KanokError> {
        Ok(argmax_rows(self.predict(x)?.view()))
    }

    /// Mean of the trees' normalized impurity importances (single-leaf trees
    /// skipped), renormalized to sum to 1; all zeros if every tree is a leaf.
    pub fn feature_importances(&self) -> Array1<f64> {
        let grown: Vec<&Tree> = self.trees.iter().filter(|t| t.node_count() > 1).collect();
        let mut imp = Array1::<f64>::zeros(self.n_features);
        if grown.is_empty() {
            return imp;
        }
        for t in &grown {
            imp += &t.feature_importances();
        }
        imp /= grown.len() as f64;
        let total = imp.sum();
        imp / total
    }
}

#[cfg(test)]
mod tests;
