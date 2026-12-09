//! XGBoost: gradient boosting with second-order gradients, regularization and
//! histogram splits (Chen & Guestrin, 2016).
//!
//! Follows XGBoost's `tree_method="hist"`:
//!
//! 1. Features are cut into at most `max_bin` bins at their quantiles.
//! 2. Each round computes the first and second derivative `g`, `h` of the loss for every row, and
//!    grows a tree level by level. A node's split maximizes
//!    `G_l²/(H_l + λ) + G_r²/(H_r + λ) − G²/(H + λ)` over the bin edges, with sums of `g` and `h`
//!    per bin (the node's histogram). Missing values go to whichever side is better.
//! 3. A leaf's value is `−G/(H + λ)`, times the learning rate.
//!
//! Only the smaller child's histogram is built from its rows; the other is the parent's minus it.

pub(crate) mod bins;
pub(crate) mod grow;
pub(crate) mod histogram;
pub(crate) mod objective;
mod predict;
mod split;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::KanokError;
use crate::rng::Rng;
use crate::validate::{check_non_negative, check_sample_weight};
use bins::Binned;
use grow::{Margins, Target, Workspace};
use objective::GradPair;
pub use objective::Objective;

/// Settings shared by [`XgbRegressor`] and [`XgbClassifier`].
#[derive(Debug, Clone, PartialEq)]
struct Params {
    n_estimators: usize,
    learning_rate: f32,
    max_depth: usize,
    max_bin: usize,
    reg_lambda: f32,
    reg_alpha: f32,
    gamma: f32,
    min_child_weight: f32,
    subsample: f64,
    colsample_bytree: f64,
    base_score: Option<f64>,
    early_stopping_rounds: Option<usize>,
    random_state: u64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.3,
            max_depth: 6,
            max_bin: 256,
            reg_lambda: 1.,
            reg_alpha: 0.,
            gamma: 0.,
            min_child_weight: 1.,
            subsample: 1.,
            colsample_bytree: 1.,
            base_score: None,
            early_stopping_rounds: None,
            random_state: 0,
        }
    }
}

macro_rules! setters {
    ($($(#[$doc:meta])* $name:ident: $t:ty),* $(,)?) => {
        $($(#[$doc])* pub fn $name(mut self, $name: $t) -> Self {
            self.params.$name = $name;
            self
        })*
    };
}

macro_rules! param_setters {
    () => {
        setters! {
            /// Boosting rounds (default 100).
            n_estimators: usize,
            /// Shrinks each tree's contribution (default 0.3).
            learning_rate: f32,
            /// Deepest allowed leaf, 1 to 30 (default 6).
            max_depth: usize,
            /// Most bins per feature, 2 to 65,535 (default 256).
            max_bin: usize,
            /// L2 penalty of the leaf values (default 1).
            reg_lambda: f32,
            /// L1 penalty of the leaf values (default 0).
            reg_alpha: f32,
            /// Smallest gain of a split (default 0).
            gamma: f32,
            /// Smallest sum of second derivatives on either side of a split (default 1).
            min_child_weight: f32,
            /// Fraction of rows per round, in `(0, 1]` (default 1).
            subsample: f64,
            /// Fraction of features per tree, in `(0, 1]` (default 1).
            colsample_bytree: f64,
            /// Starting prediction (a probability for two classes); estimated if `None`.
            base_score: Option<f64>,
            /// Stop after this many rounds without a better loss on the evaluation set.
            early_stopping_rounds: Option<usize>,
            /// Seed of `subsample` and `colsample_bytree`.
            random_state: u64,
        }
    };
}

/// XGBoost for regression (squared error).
#[derive(Debug, Clone, Default)]
pub struct XgbRegressor {
    params: Params,
}

/// XGBoost for classification (log loss); classes are `0..K`.
#[derive(Debug, Clone, Default)]
pub struct XgbClassifier {
    params: Params,
}

impl XgbRegressor {
    pub fn new() -> Self {
        Self::default()
    }

    param_setters!();

    pub fn fit(&self, x: ArrayView2<f32>, y: ArrayView1<f64>) -> Result<XgbModel, KanokError> {
        self.fit_with(x, y, None, None)
    }

    /// [`fit`](Self::fit) with row weights and an evaluation set for early stopping.
    pub fn fit_with(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<f64>,
        sample_weight: Option<ArrayView1<f64>>,
        eval: Option<(ArrayView2<f32>, ArrayView1<f64>)>,
    ) -> Result<XgbModel, KanokError> {
        let y = targets(y)?;
        let eval = eval
            .map(|(x, y)| Ok::<_, KanokError>((x, targets(y)?)))
            .transpose()?;
        let objective = Objective::SquaredError;
        train(objective, x, &y, sample_weight, eval, &self.params)
    }
}

impl XgbClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    param_setters!();

    /// Fits on class labels `0..K` (`K` = largest label + 1, at least 2).
    pub fn fit(&self, x: ArrayView2<f32>, y: ArrayView1<u32>) -> Result<XgbModel, KanokError> {
        self.fit_with(x, y, None, None)
    }

    /// [`fit`](Self::fit) with row weights and an evaluation set for early stopping.
    pub fn fit_with(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<u32>,
        sample_weight: Option<ArrayView1<f64>>,
        eval: Option<(ArrayView2<f32>, ArrayView1<u32>)>,
    ) -> Result<XgbModel, KanokError> {
        let classes = y.iter().max().map_or(0, |&m| m as usize + 1);
        let objective = match classes {
            0 | 1 => {
                let what = "classification needs at least 2 classes";
                return Err(KanokError::InvalidInput(what.into()));
            }
            2 => Objective::Logistic,
            k => Objective::Softmax(k),
        };
        let labels = |y: ArrayView1<u32>| y.iter().map(|&c| c as f32).collect::<Vec<f32>>();
        if let Some((_, y)) = eval
            && y.iter().any(|&c| c as usize >= classes)
        {
            let what = "the evaluation set has a class that y doesn't";
            return Err(KanokError::InvalidInput(what.into()));
        }
        let eval = eval.map(|(x, y)| (x, labels(y)));
        train(objective, x, &labels(y), sample_weight, eval, &self.params)
    }
}

/// One node of a fitted tree.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// Id of the left child; the right one follows it. `None` for a leaf.
    pub left: Option<u32>,
    /// Feature tested: `x[feature] < threshold` goes left.
    pub feature: u32,
    pub threshold: f32,
    /// Whether a missing value goes left.
    pub default_left: bool,
    /// Prediction of a leaf (learning rate included).
    pub value: f32,
    /// How much the split lowers the loss.
    pub gain: f32,
    /// Sum of the rows' second derivatives.
    pub cover: f32,
}

/// A fitted model.
#[derive(Debug, Clone, PartialEq)]
pub struct XgbModel {
    objective: Objective,
    n_features: usize,
    base_margin: Vec<f32>,
    /// `rounds × columns` trees.
    trees: Vec<Vec<Node>>,
    eval_loss: Vec<f64>,
    best_iteration: Option<usize>,
}

impl XgbModel {
    pub fn objective(&self) -> Objective {
        self.objective
    }

    /// All trees, round by round (one per class within a round of `K > 2` classes).
    pub fn trees(&self) -> &[Vec<Node>] {
        &self.trees
    }

    pub fn base_margin(&self) -> &[f32] {
        &self.base_margin
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Loss on the evaluation set after each round: RMSE or mean log loss.
    pub fn eval_loss(&self) -> &[f64] {
        &self.eval_loss
    }

    /// The round with the lowest evaluation loss, if stopped early or allowed to.
    pub fn best_iteration(&self) -> Option<usize> {
        self.best_iteration
    }

    /// Sums of the trees, `n × columns`; NaN is a missing value.
    pub fn margin(&self, x: ArrayView2<f32>) -> Result<Array2<f32>, KanokError> {
        check_x(x, Some(self.n_features))?;
        let columns = self.objective.columns();
        let rounds = match self.best_iteration {
            Some(best) => best + 1,
            None => self.trees.len() / columns,
        };
        let mut out = Vec::with_capacity(x.nrows() * columns);
        for _ in 0..x.nrows() {
            out.extend_from_slice(&self.base_margin);
        }
        predict::add(&self.trees[..rounds * columns], x, columns, &mut out);
        Ok(Array2::from_shape_vec((x.nrows(), columns), out).expect("rows x columns values"))
    }

    /// Predicted values `n × 1` for regression, class probabilities `n × K` otherwise.
    pub fn predict(&self, x: ArrayView2<f32>) -> Result<Array2<f32>, KanokError> {
        let mut p = self.margin(x)?;
        self.objective
            .transform(p.as_slice_mut().expect("standard layout"));
        if self.objective != Objective::Logistic {
            return Ok(p);
        }
        let p1 = p.column(0);
        Ok(Array2::from_shape_fn((x.nrows(), 2), |(i, k)| {
            if k == 1 { p1[i] } else { 1. - p1[i] }
        }))
    }

    /// Mean gain of the splits on each feature, summing to 1 (all zero without splits).
    pub fn feature_importances(&self) -> Array1<f32> {
        let mut gain = vec![(0f64, 0usize); self.n_features];
        for node in self.trees.iter().flatten().filter(|n| n.left.is_some()) {
            let g = &mut gain[node.feature as usize];
            *g = (g.0 + f64::from(node.gain), g.1 + 1);
        }
        let mean = gain.iter().map(|(g, n)| g / (*n).max(1) as f64);
        let mean: Vec<f64> = mean.collect();
        let total: f64 = mean.iter().sum();
        let total = if total > 0. { total } else { 1. };
        mean.iter().map(|m| (m / total) as f32).collect()
    }
}

/// Checks features: not empty, and no infinity (NaN is a missing value).
pub(crate) fn check_x(x: ArrayView2<f32>, features: Option<usize>) -> Result<(), KanokError> {
    if let Some(expected) = features
        && x.ncols() != expected
    {
        return Err(KanokError::DimensionMismatch {
            expected,
            got: x.ncols(),
        });
    }
    // No early exit within a row, so that the loop is vectorized.
    let bad = |row: ArrayView1<f32>| match row.to_slice() {
        Some(row) => row.iter().fold(false, |bad, v| bad | v.is_infinite()),
        None => row.iter().any(|v| v.is_infinite()),
    };
    if x.axis_iter(ndarray::Axis(0))
        .into_par_iter()
        .with_min_len(256)
        .any(bad)
    {
        return Err(KanokError::InvalidInput(
            "X must not contain infinity".into(),
        ));
    }
    Ok(())
}

pub(crate) fn targets(y: ArrayView1<f64>) -> Result<Vec<f32>, KanokError> {
    let y: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    if y.iter().all(|v| v.is_finite()) {
        Ok(y)
    } else {
        Err(KanokError::InvalidInput(
            "y must not contain NaN or infinity, or values too large for f32".into(),
        ))
    }
}

pub(crate) fn check_rows(x: ArrayView2<f32>, y: &[f32]) -> Result<(), KanokError> {
    if x.is_empty() {
        return Err(KanokError::InvalidInput("X has no values".into()));
    }
    if x.nrows() != y.len() {
        return Err(KanokError::InvalidInput(format!(
            "X has {} samples but y has {}",
            x.nrows(),
            y.len()
        )));
    }
    if x.nrows() > u32::MAX as usize {
        return Err(KanokError::InvalidInput("X has too many samples".into()));
    }
    Ok(())
}

impl Params {
    fn check(&self, objective: Objective, has_eval: bool) -> Result<(), KanokError> {
        let invalid = |what: String| Err(KanokError::InvalidParameter(what));
        if self.n_estimators == 0 {
            return invalid("n_estimators must be >= 1".into());
        }
        if !(1..=30).contains(&self.max_depth) {
            return invalid(format!("max_depth must be 1 to 30, got {}", self.max_depth));
        }
        if !(2..=65_535).contains(&self.max_bin) {
            return invalid(format!("max_bin must be 2 to 65535, got {}", self.max_bin));
        }
        for (name, v) in [
            ("learning_rate", self.learning_rate),
            ("reg_lambda", self.reg_lambda),
            ("reg_alpha", self.reg_alpha),
            ("gamma", self.gamma),
            ("min_child_weight", self.min_child_weight),
        ] {
            check_non_negative(name, f64::from(v))?;
        }
        for (name, v) in [
            ("subsample", self.subsample),
            ("colsample_bytree", self.colsample_bytree),
        ] {
            if !(v > 0. && v <= 1.) {
                return invalid(format!("{name} must be in (0, 1], got {v}"));
            }
        }
        if let Some(b) = self.base_score {
            let inside = objective != Objective::Logistic || (b > 0. && b < 1.);
            if !(b.is_finite() && inside) {
                return invalid(format!("base_score can't be {b} here"));
            }
        }
        if self.early_stopping_rounds.is_some() && !has_eval {
            return invalid("early_stopping_rounds needs an evaluation set".into());
        }
        Ok(())
    }
}

fn train(
    objective: Objective,
    x: ArrayView2<f32>,
    y: &[f32],
    sample_weight: Option<ArrayView1<f64>>,
    eval: Option<(ArrayView2<f32>, Vec<f32>)>,
    p: &Params,
) -> Result<XgbModel, KanokError> {
    p.check(objective, eval.is_some())?;
    check_rows(x, y)?;
    check_x(x, None)?;
    if let Some(w) = sample_weight {
        check_sample_weight(w, x.nrows())?;
    }
    if let Some((x_eval, y_eval)) = &eval {
        check_rows(*x_eval, y_eval)?;
        check_x(*x_eval, Some(x.ncols()))?;
    }
    let (n, columns) = (x.nrows(), objective.columns());
    let w: Option<Vec<f32>> = sample_weight.map(|w| w.iter().map(|&v| v as f32).collect());
    let w = w.as_deref();
    let data = Binned::new(x, sample_weight, p.max_bin);
    let base_margin = match p.base_score {
        Some(b) => vec![objective.to_margin(b as f32); columns],
        None => objective.base_margin(y, w),
    };

    let margins = Margins::new(n, &base_margin);
    let mut margin = vec![0.; n * columns];
    let mut gradients = vec![vec![[0.; 2]; n]; columns];
    let mut eval_margin = base_margin.repeat(eval.as_ref().map_or(0, |e| e.1.len()));
    let mut work = Workspace::default();
    let mut rng = Rng::new(p.random_state);
    let mut model = XgbModel {
        objective,
        n_features: x.ncols(),
        base_margin,
        trees: Vec::with_capacity(p.n_estimators * columns),
        eval_loss: Vec::new(),
        best_iteration: None,
    };
    for round in 0..p.n_estimators {
        margins.copy_to(&mut margin);
        objective.gradients(&margin, y, w, &mut gradients);
        for (column, gradients) in gradients.iter_mut().enumerate() {
            if p.subsample < 1. {
                drop_rows(gradients, p.subsample, rng.next_u64());
            }
            let features = sample_features(x.ncols(), p.colsample_bytree, &mut rng);
            let target = Target {
                margins: &margins,
                column,
            };
            let tree = grow::grow(&data, &features, gradients, p, &target, &mut work);
            model.trees.push(tree);
        }
        if let Some((x_eval, y_eval)) = &eval {
            let new = &model.trees[round * columns..];
            predict::add(new, *x_eval, columns, &mut eval_margin);
            let loss = objective.loss(&eval_margin, y_eval);
            model.eval_loss.push(loss);
            let best = model.best_iteration.unwrap_or(0);
            if let Some(patience) = p.early_stopping_rounds {
                if round == 0 || loss < model.eval_loss[best] {
                    model.best_iteration = Some(round);
                } else if round - best >= patience {
                    break;
                }
            }
        }
    }
    Ok(model)
}

/// Sets the gradients of the rows left out to zero, so they have no say in the tree.
fn drop_rows(gradients: &mut [GradPair], keep: f64, seed: u64) {
    const ROWS: usize = 1 << 14;
    gradients
        .par_chunks_mut(ROWS)
        .enumerate()
        .for_each(|(c, part)| {
            // A generator per block: the same draws on any number of threads.
            let mut rng = Rng::new(seed.wrapping_add(c as u64));
            for g in part {
                if rng.next_f64() >= keep {
                    *g = [0.; 2];
                }
            }
        });
}

/// A share of the features, at least one, in increasing order.
fn sample_features(d: usize, share: f64, rng: &mut Rng) -> Vec<usize> {
    let mut all: Vec<usize> = (0..d).collect();
    let n = ((share * d as f64) as usize).max(1);
    if n < d {
        for i in 0..n {
            all.swap(i, i + rng.below(d - i));
        }
        all.truncate(n);
        all.sort_unstable();
    }
    all
}

#[cfg(test)]
mod tests;
