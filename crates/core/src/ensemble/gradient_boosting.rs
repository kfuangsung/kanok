//! Gradient boosting: trees added one at a time, each fitted to the
//! negative gradient of the loss at the current predictions (Friedman, 2001).
//!
//! Follows scikit-learn's `GradientBoostingRegressor` (squared error) and
//! `GradientBoostingClassifier` (log loss):
//!
//! 1. Start from a constant: the mean target, or the log-odds of the class
//!    frequencies.
//! 2. Each stage computes the negative gradient (`y − ŷ`, or `y − p` for
//!    classification), fits a squared-error regression tree to it, and adds
//!    `learning_rate × tree` to the raw predictions.
//! 3. For log loss, each leaf's value is then replaced by one Newton step,
//!    `Σ g / Σ p(1 − p)` over its samples (scaled by `(K − 1)/K` for `K > 2`
//!    classes), which fits the loss better than the mean gradient.
//!
//! With `K > 2` classes each stage fits one tree per class on the softmax
//! probabilities from the start of the stage. With `subsample < 1`, each stage
//! trains on a random subset of rows (stochastic gradient boosting).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::KanokError;
use crate::rng::Rng;
use crate::tree::{Tree, TreeParams, fit_regression, prepare, tree_param_setters};
use crate::validate::{check_features, check_non_negative};

/// The loss being minimized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    /// Squared error (regression).
    SquaredError,
    /// Log loss with two classes (one tree per stage).
    Binomial,
    /// Log loss with `K > 2` classes (`K` trees per stage).
    Multinomial,
}

#[derive(Debug, Clone, PartialEq)]
struct BoostParams {
    n_estimators: usize,
    learning_rate: f64,
    subsample: f64,
    tree: TreeParams,
}

impl Default for BoostParams {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            subsample: 1.,
            tree: TreeParams {
                max_depth: Some(3),
                ..TreeParams::default()
            },
        }
    }
}

macro_rules! boost_setters {
    () => {
        /// Number of boosting stages (default 100).
        pub fn n_estimators(mut self, n: usize) -> Self {
            self.boost.n_estimators = n;
            self
        }

        /// Shrinks each tree's contribution (default 0.1).
        pub fn learning_rate(mut self, rate: f64) -> Self {
            self.boost.learning_rate = rate;
            self
        }

        /// Fraction of rows each stage trains on, in `(0, 1]` (default 1).
        pub fn subsample(mut self, fraction: f64) -> Self {
            self.boost.subsample = fraction;
            self
        }
    };
}

/// Gradient boosting for regression with squared error.
#[derive(Debug, Clone, Default)]
pub struct GradientBoostingRegressor {
    boost: BoostParams,
}

impl GradientBoostingRegressor {
    pub fn new() -> Self {
        Self::default()
    }

    boost_setters!();
    tree_param_setters!(boost.tree);

    pub fn fit(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<f64>,
    ) -> Result<GradientBoosting, KanokError> {
        self.fit_weighted(x, y, None)
    }

    pub fn fit_weighted(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<f64>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<GradientBoosting, KanokError> {
        boost(x, y, sample_weight, Loss::SquaredError, 1, &self.boost)
    }
}

/// Gradient boosting for classification with log loss; classes are `0..K`.
#[derive(Debug, Clone, Default)]
pub struct GradientBoostingClassifier {
    boost: BoostParams,
}

impl GradientBoostingClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    boost_setters!();
    tree_param_setters!(boost.tree);

    /// Fits on class labels `0..K` (`K` = largest label + 1, at least 2).
    pub fn fit(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<u32>,
    ) -> Result<GradientBoosting, KanokError> {
        self.fit_weighted(x, y, None)
    }

    pub fn fit_weighted(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<u32>,
        sample_weight: Option<ArrayView1<f64>>,
    ) -> Result<GradientBoosting, KanokError> {
        let n_classes = y.iter().max().map_or(0, |&m| m as usize + 1);
        if n_classes < 2 {
            return Err(KanokError::InvalidInput(
                "classification needs at least 2 classes".into(),
            ));
        }
        let (loss, k) = if n_classes == 2 {
            (Loss::Binomial, 1)
        } else {
            (Loss::Multinomial, n_classes)
        };
        boost(
            x,
            y.mapv(f64::from).view(),
            sample_weight,
            loss,
            k,
            &self.boost,
        )
    }
}

/// A fitted gradient-boosting model.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoosting {
    loss: Loss,
    /// Initial raw prediction, one per tree column.
    init: Array1<f64>,
    /// `stages × columns` trees.
    trees: Vec<Vec<Tree>>,
    learning_rate: f64,
    n_features: usize,
    train_score: Vec<f64>,
}

impl GradientBoosting {
    pub fn loss(&self) -> Loss {
        self.loss
    }

    /// The trees of each stage (one per class column for multiclass).
    pub fn stages(&self) -> &[Vec<Tree>] {
        &self.trees
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Training loss after each stage, on the in-bag rows (scikit-learn's
    /// `train_score_`): mean squared error, `2 ×` mean log loss for two
    /// classes, mean log loss for more.
    pub fn train_score(&self) -> &[f64] {
        &self.train_score
    }

    /// Raw predictions `n × columns`: the regression value, the log-odds of
    /// class 1, or one score per class (softmax gives the probabilities).
    pub fn decision_function(&self, x: ArrayView2<f32>) -> Result<Array2<f64>, KanokError> {
        check_features(x, self.n_features)?;
        let mut raw = Array2::from_shape_fn((x.nrows(), self.init.len()), |(_, k)| self.init[k]);
        for stage in &self.trees {
            for (k, tree) in stage.iter().enumerate() {
                let leaf_values = tree.values();
                let leaves = tree.apply_unchecked(x);
                for (r, &leaf) in raw.column_mut(k).iter_mut().zip(&leaves) {
                    *r += self.learning_rate * leaf_values[[leaf, 0]];
                }
            }
        }
        Ok(raw)
    }

    /// Predictions: `n × 1` values for regression, `n × K` class
    /// probabilities for classification.
    pub fn predict(&self, x: ArrayView2<f32>) -> Result<Array2<f64>, KanokError> {
        let raw = self.decision_function(x)?;
        Ok(match self.loss {
            Loss::SquaredError => raw,
            Loss::Binomial => {
                let mut p = Array2::zeros((raw.nrows(), 2));
                for (mut row, &r) in p.rows_mut().into_iter().zip(raw.column(0)) {
                    let p1 = sigmoid(r);
                    row[0] = 1. - p1;
                    row[1] = p1;
                }
                p
            }
            Loss::Multinomial => {
                let mut p = raw;
                for mut row in p.rows_mut() {
                    softmax(row.as_slice_mut().expect("standard layout"));
                }
                p
            }
        })
    }

    /// Mean of the stage trees' unnormalized importances (single-leaf trees
    /// skipped), normalized to sum to 1, as scikit-learn computes them.
    pub fn feature_importances(&self) -> Array1<f64> {
        let grown: Vec<&Tree> = self
            .trees
            .iter()
            .flatten()
            .filter(|t| t.node_count() > 1)
            .collect();
        if grown.is_empty() {
            return Array1::zeros(self.n_features);
        }
        let mut imp = Array1::<f64>::zeros(self.n_features);
        for t in &grown {
            imp += &t.raw_feature_importances();
        }
        imp /= grown.len() as f64;
        let total = imp.sum();
        imp / total
    }
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0. {
        1. / (1. + (-z).exp())
    } else {
        let e = z.exp();
        e / (1. + e)
    }
}

fn softmax(row: &mut [f64]) {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in row.iter_mut() {
        *v /= sum;
    }
}

/// `log(1 + e^z)` without overflow.
fn softplus(z: f64) -> f64 {
    if z > 0. {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

fn weighted_mean(values: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (sum, total) = values.fold((0., 0.), |(s, t), (v, w)| (s + w * v, t + w));
    sum / total
}

/// scikit-learn's `_safe_divide`: 0 when the denominator is (nearly) zero.
fn safe_divide(numerator: f64, denominator: f64) -> f64 {
    if denominator.abs() < 1e-150 {
        0.
    } else {
        numerator / denominator
    }
}

fn boost(
    x: ArrayView2<f32>,
    y: ArrayView1<f64>,
    sample_weight: Option<ArrayView1<f64>>,
    loss: Loss,
    columns: usize,
    p: &BoostParams,
) -> Result<GradientBoosting, KanokError> {
    let (xt, w) = prepare(x, y, sample_weight)?;
    if p.n_estimators == 0 {
        return Err(KanokError::InvalidParameter(
            "n_estimators must be >= 1".into(),
        ));
    }
    check_non_negative("learning_rate", p.learning_rate)?;
    if !(p.subsample > 0. && p.subsample <= 1.) {
        return Err(KanokError::InvalidParameter(format!(
            "subsample must be in (0, 1], got {}",
            p.subsample
        )));
    }
    p.tree.limits(x.ncols())?;
    let n = x.nrows();
    let y = y.to_vec();

    // 1. Constant start.
    let init: Array1<f64> = match loss {
        Loss::SquaredError => {
            Array1::from_elem(1, weighted_mean(y.iter().copied().zip(w.iter().copied())))
        }
        Loss::Binomial | Loss::Multinomial => {
            let n_classes = if loss == Loss::Binomial { 2 } else { columns };
            let total: f64 = w.iter().sum();
            let mut prior = vec![0.; n_classes];
            for (&c, &wi) in y.iter().zip(&w) {
                prior[c as usize] += wi;
            }
            let eps = f64::EPSILON;
            let prior: Vec<f64> = prior
                .iter()
                .map(|c| (c / total).clamp(eps, 1. - eps))
                .collect();
            if loss == Loss::Binomial {
                Array1::from_elem(1, (prior[1] / (1. - prior[1])).ln())
            } else {
                // Symmetric multinomial logit: log p_k minus the mean of the logs.
                let logs: Vec<f64> = prior.iter().map(|q| q.ln()).collect();
                let mean = logs.iter().sum::<f64>() / n_classes as f64;
                logs.iter().map(|l| l - mean).collect()
            }
        }
    };
    let mut raw = Array2::from_shape_fn((n, columns), |(_, k)| init[k]);

    let mut rng = Rng::new(p.tree.random_state);
    let n_inbag = ((p.subsample * n as f64) as usize).max(1);
    let mut order: Vec<usize> = (0..n).collect();
    let mut in_bag = vec![true; n];
    let mut stage_w = w.clone();
    let mut neg_grad = Array2::<f64>::zeros((n, columns));
    let mut trees = Vec::with_capacity(p.n_estimators);
    let mut train_score = Vec::with_capacity(p.n_estimators);

    for _ in 0..p.n_estimators {
        if p.subsample < 1. {
            // n_inbag distinct rows (partial Fisher–Yates).
            for i in 0..n_inbag {
                let j = i + rng.below(n - i);
                order.swap(i, j);
            }
            in_bag.fill(false);
            for &i in &order[..n_inbag] {
                in_bag[i] = true;
            }
            for i in 0..n {
                stage_w[i] = if in_bag[i] { w[i] } else { 0. };
            }
        }

        // 2. Negative gradient at the start of the stage.
        for (i, mut g) in neg_grad.rows_mut().into_iter().enumerate() {
            let r = raw.row(i);
            match loss {
                Loss::SquaredError => g[0] = y[i] - r[0],
                Loss::Binomial => g[0] = y[i] - sigmoid(r[0]),
                Loss::Multinomial => {
                    let mut probs = r.to_vec();
                    softmax(&mut probs);
                    for k in 0..columns {
                        g[k] = f64::from(u8::from(y[i] as usize == k)) - probs[k];
                    }
                }
            }
        }

        let mut stage = Vec::with_capacity(columns);
        for k in 0..columns {
            let target = neg_grad.column(k).to_vec();
            let params = TreeParams {
                random_state: rng.next_u64(),
                ..p.tree.clone()
            };
            let mut tree = fit_regression(xt.view(), &target, &stage_w, &params, true)?;
            let leaves = tree.apply_unchecked(x);

            // 3. Newton step per leaf for log loss.
            if loss != Loss::SquaredError {
                let nodes = tree.node_count();
                let (mut num, mut den, mut tot) =
                    (vec![0.; nodes], vec![0.; nodes], vec![0.; nodes]);
                for i in (0..n).filter(|&i| in_bag[i]) {
                    let leaf = leaves[i];
                    let g = target[i];
                    let yk = if loss == Loss::Binomial {
                        y[i]
                    } else {
                        f64::from(u8::from(y[i] as usize == k))
                    };
                    let prob = yk - g;
                    num[leaf] += stage_w[i] * g;
                    den[leaf] += stage_w[i] * prob * (1. - prob);
                    tot[leaf] += stage_w[i];
                }
                let scale = if loss == Loss::Multinomial {
                    (columns as f64 - 1.) / columns as f64
                } else {
                    1.
                };
                let mut values = tree.values_mut();
                for leaf in 0..nodes {
                    if tot[leaf] > 0. {
                        values[[leaf, 0]] =
                            safe_divide(scale * num[leaf] / tot[leaf], den[leaf] / tot[leaf]);
                    }
                }
            }

            let values = tree.values();
            for (r, &leaf) in raw.column_mut(k).iter_mut().zip(&leaves) {
                *r += p.learning_rate * values[[leaf, 0]];
            }
            stage.push(tree);
        }
        trees.push(stage);
        train_score.push(training_loss(loss, &y, raw.view(), &stage_w));
    }

    Ok(GradientBoosting {
        loss,
        init,
        trees,
        learning_rate: p.learning_rate,
        n_features: x.ncols(),
        train_score,
    })
}

/// scikit-learn's `train_score_`: weighted mean loss over rows with weight > 0.
fn training_loss(loss: Loss, y: &[f64], raw: ArrayView2<f64>, w: &[f64]) -> f64 {
    let per_row = raw.axis_iter(Axis(0)).zip(y).map(|(r, &yi)| match loss {
        Loss::SquaredError => (yi - r[0]).powi(2),
        // 2 × (log(1 + e^z) − y·z): the binomial deviance.
        Loss::Binomial => 2. * (softplus(r[0]) - yi * r[0]),
        Loss::Multinomial => {
            let max = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = max + r.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
            lse - r[yi as usize]
        }
    });
    weighted_mean(per_row.zip(w.iter().copied()))
}

#[cfg(test)]
mod tests;
