//! LightGBM: gradient boosting with histogram splits, trees grown leaf by leaf (Ke et al., 2017).
//!
//! Follows the lightgbm library's CPU `gbdt`, so that both grow the same trees:
//!
//! 1. Each feature is cut into at most `max_bin` bins, found on a sample of at most
//!    `subsample_for_bin` rows that LightGBM's own generator draws. Zero has a bin of its own, and
//!    missing values one at the end if the training data has any.
//! 2. Each round computes the first and second derivative `g`, `h` of the loss for every row, and
//!    grows a tree by splitting, again and again, the leaf whose best split lowers the loss the
//!    most, until it has `num_leaves` leaves. A split maximizes
//!    `G_l²/(H_l + λ) + G_r²/(H_r + λ) − G²/(H + λ)` over the bins, and needs
//!    `min_child_samples` rows on each side. Missing values go to whichever side is better.
//! 3. A leaf's value is `−G/(H + λ)`, times the learning rate.
//!
//! Only the smaller child's histogram is built from its rows; the other is the parent's minus it.
//! A feature that has no good split in a leaf isn't looked at in its children.

mod bins;
mod grow;
mod objective;
mod random;
mod split;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

use crate::KanokError;
use crate::validate::{check_non_negative, check_sample_weight};
use crate::xgboost::objective::GradPair;
use crate::xgboost::{check_rows, check_x, targets};
use bins::{BinParams, Dataset};
use grow::{Grown, Workspace};
pub use objective::Objective;
use random::{Random, Seeds};
use split::EPSILON;

/// How a split sends missing values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Missing {
    /// The feature had no missing values when trained: a missing value counts as zero.
    None,
    /// Missing values go the split's default way.
    NaN,
}

/// How the rows of each tree are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sampling {
    /// All rows, or a random share of them with `subsample` and `subsample_freq` (default).
    #[default]
    Bagging,
    /// Gradient-based one-side sampling: the `top_rate` share of rows with the largest
    /// `|gradient × hessian|`, and an `other_rate` share of the others drawn at random, their
    /// gradients scaled up to make up for the rest. Starts after `1 / learning_rate` rounds.
    Goss,
}

/// Settings shared by [`LgbmRegressor`] and [`LgbmClassifier`].
#[derive(Debug, Clone, PartialEq)]
struct Params {
    n_estimators: usize,
    learning_rate: f64,
    num_leaves: usize,
    max_depth: Option<usize>,
    max_bin: usize,
    subsample_for_bin: usize,
    min_split_gain: f64,
    min_child_weight: f64,
    min_child_samples: usize,
    subsample: f64,
    subsample_freq: usize,
    colsample_bytree: f64,
    reg_alpha: f64,
    reg_lambda: f64,
    early_stopping_round: Option<usize>,
    random_state: Option<i32>,
    categorical_feature: Vec<usize>,
    max_cat_to_onehot: usize,
    max_cat_threshold: usize,
    cat_smooth: f64,
    cat_l2: f64,
    min_data_per_group: usize,
    data_sample_strategy: Sampling,
    top_rate: f64,
    other_rate: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            num_leaves: 31,
            max_depth: None,
            max_bin: 255,
            subsample_for_bin: 200_000,
            min_split_gain: 0.,
            min_child_weight: 1e-3,
            min_child_samples: 20,
            subsample: 1.,
            subsample_freq: 0,
            colsample_bytree: 1.,
            reg_alpha: 0.,
            reg_lambda: 0.,
            early_stopping_round: None,
            random_state: None,
            categorical_feature: Vec::new(),
            max_cat_to_onehot: 4,
            max_cat_threshold: 32,
            cat_smooth: 10.,
            cat_l2: 10.,
            min_data_per_group: 100,
            data_sample_strategy: Sampling::Bagging,
            top_rate: 0.2,
            other_rate: 0.1,
        }
    }
}

/// Smallest number of rows in a bin, as LightGBM's default `min_data_in_bin`.
const MIN_DATA_IN_BIN: usize = 3;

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
            /// Shrinks each tree's contribution (default 0.1).
            learning_rate: f64,
            /// Most leaves of a tree, 2 to 131,072 (default 31).
            num_leaves: usize,
            /// Deepest allowed leaf; `None` for no limit (default).
            max_depth: Option<usize>,
            /// Most bins per feature, 2 to 65,535 (default 255).
            max_bin: usize,
            /// Rows sampled to find the bins (default 200,000).
            subsample_for_bin: usize,
            /// Smallest gain of a split (default 0).
            min_split_gain: f64,
            /// Smallest sum of second derivatives in a leaf (default 0.001).
            min_child_weight: f64,
            /// Fewest rows in a leaf (default 20).
            min_child_samples: usize,
            /// Fraction of rows drawn every `subsample_freq` rounds, in `(0, 1]` (default 1).
            subsample: f64,
            /// Rounds between draws of the rows; 0 turns the drawing off (default).
            subsample_freq: usize,
            /// Fraction of features per tree, in `(0, 1]` (default 1).
            colsample_bytree: f64,
            /// L1 penalty of the leaf values (default 0).
            reg_alpha: f64,
            /// L2 penalty of the leaf values (default 0).
            reg_lambda: f64,
            /// Stop after this many rounds without a better loss on the evaluation set.
            early_stopping_round: Option<usize>,
            /// LightGBM's `seed`, from which the samples of rows and features are drawn; `None`
            /// uses LightGBM's default seeds.
            random_state: Option<i32>,
            /// Features holding categories: whole numbers, with negative values counting as
            /// missing (default none).
            categorical_feature: Vec<usize>,
            /// Categorical features with at most this many bins (one per category, plus one for
            /// missing and rare values) split one category from the rest (default 4).
            max_cat_to_onehot: usize,
            /// Most categories on the left of a categorical split (default 32).
            max_cat_threshold: usize,
            /// Added to a category's sum of second derivatives when ordering the categories, and
            /// the fewest rows a category needs to be ordered (default 10).
            cat_smooth: f64,
            /// L2 penalty added to `reg_lambda` for splits of several categories (default 10).
            cat_l2: f64,
            /// Fewest rows per added group of categories in a categorical split (default 100).
            min_data_per_group: usize,
            /// How the rows of each tree are chosen (default [`Sampling::Bagging`]).
            data_sample_strategy: Sampling,
            /// With [`Sampling::Goss`], the share of rows kept for their large gradients (default 0.2).
            top_rate: f64,
            /// With [`Sampling::Goss`], the share of rows drawn from the others (default 0.1).
            other_rate: f64,
        }
    };
}

/// LightGBM for regression (squared error).
#[derive(Debug, Clone, Default)]
pub struct LgbmRegressor {
    params: Params,
}

/// LightGBM for classification (log loss); classes are `0..K`.
#[derive(Debug, Clone, Default)]
pub struct LgbmClassifier {
    params: Params,
}

impl LgbmRegressor {
    pub fn new() -> Self {
        Self::default()
    }

    param_setters!();

    pub fn fit(&self, x: ArrayView2<f32>, y: ArrayView1<f64>) -> Result<LgbmModel, KanokError> {
        self.fit_with(x, y, None, None)
    }

    /// [`fit`](Self::fit) with row weights and an evaluation set for early stopping.
    pub fn fit_with(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<f64>,
        sample_weight: Option<ArrayView1<f64>>,
        eval: Option<(ArrayView2<f32>, ArrayView1<f64>)>,
    ) -> Result<LgbmModel, KanokError> {
        let y = targets(y)?;
        let eval = eval
            .map(|(x, y)| Ok::<_, KanokError>((x, targets(y)?)))
            .transpose()?;
        train(
            Objective::Regression,
            x,
            &y,
            sample_weight,
            eval,
            &self.params,
        )
    }
}

impl LgbmClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    param_setters!();

    /// Fits on class labels `0..K` (`K` = largest label + 1, at least 2).
    pub fn fit(&self, x: ArrayView2<f32>, y: ArrayView1<u32>) -> Result<LgbmModel, KanokError> {
        self.fit_with(x, y, None, None)
    }

    /// [`fit`](Self::fit) with row weights and an evaluation set for early stopping.
    pub fn fit_with(
        &self,
        x: ArrayView2<f32>,
        y: ArrayView1<u32>,
        sample_weight: Option<ArrayView1<f64>>,
        eval: Option<(ArrayView2<f32>, ArrayView1<u32>)>,
    ) -> Result<LgbmModel, KanokError> {
        let classes = y.iter().max().map_or(0, |&m| m as usize + 1);
        let objective = match classes {
            0 | 1 => {
                let what = "classification needs at least 2 classes";
                return Err(KanokError::InvalidInput(what.into()));
            }
            2 => Objective::Binary,
            k => Objective::Multiclass(k),
        };
        if let Some((_, y)) = eval
            && y.iter().any(|&c| c as usize >= classes)
        {
            let what = "the evaluation set has a class that y doesn't";
            return Err(KanokError::InvalidInput(what.into()));
        }
        let labels = |y: ArrayView1<u32>| y.iter().map(|&c| c as f32).collect::<Vec<f32>>();
        let eval = eval.map(|(x, y)| (x, labels(y)));
        train(objective, x, &labels(y), sample_weight, eval, &self.params)
    }
}

/// One node of a fitted tree.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// Id of the left child; the right one follows it. `None` for a leaf.
    pub left: Option<u32>,
    /// Feature tested: `x[feature] <= threshold` goes left.
    pub feature: u32,
    pub threshold: f64,
    /// Whether a missing value goes left (when `missing` is [`Missing::NaN`]).
    pub default_left: bool,
    pub missing: Missing,
    /// For a split on a categorical feature, the categories that go left, in order; all other
    /// values, missing and negative ones included, go right. `threshold` is then unused.
    pub categories: Option<Vec<i32>>,
    /// A leaf's prediction (learning rate included); for a split, what it was as a leaf.
    pub value: f64,
    /// How much the split lowers the loss.
    pub gain: f32,
    /// Training rows that reached the node, and the sum of their second derivatives.
    pub count: u32,
    pub weight: f64,
}

impl Node {
    fn goes_left(&self, v: f32) -> bool {
        if let Some(categories) = &self.categories {
            return !v.is_nan() && v as i32 >= 0 && categories.binary_search(&(v as i32)).is_ok();
        }
        let v = f64::from(v);
        if v.is_nan() {
            return match self.missing {
                Missing::NaN => self.default_left,
                Missing::None => 0. <= self.threshold,
            };
        }
        v <= self.threshold
    }
}

/// A fitted model.
#[derive(Debug, Clone, PartialEq)]
pub struct LgbmModel {
    objective: Objective,
    n_features: usize,
    /// `rounds × columns` trees; the first round's include the starting scores.
    trees: Vec<Vec<Node>>,
    eval_loss: Vec<f64>,
    best_iteration: Option<usize>,
}

/// What feature importances count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Importance {
    /// Splits on the feature.
    Split,
    /// Total gain of those splits.
    Gain,
}

impl LgbmModel {
    pub fn objective(&self) -> Objective {
        self.objective
    }

    /// All trees, round by round (one per class within a round of `K > 2` classes). Those of
    /// the first round add the starting score to their leaves, as LightGBM's do.
    pub fn trees(&self) -> &[Vec<Node>] {
        &self.trees
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Loss on the evaluation set after each round: mean squared error or mean log loss.
    pub fn eval_loss(&self) -> &[f64] {
        &self.eval_loss
    }

    /// With early stopping, the round with the lowest evaluation loss (counted from 0).
    pub fn best_iteration(&self) -> Option<usize> {
        self.best_iteration
    }

    /// The trees predictions use: up to the best round, if there is one.
    fn used(&self) -> &[Vec<Node>] {
        let columns = self.objective.columns();
        let rounds = match self.best_iteration {
            Some(best) => best + 1,
            None => self.trees.len() / columns,
        };
        &self.trees[..rounds * columns]
    }

    /// Sums of the trees, `n × columns`; NaN is a missing value.
    pub fn margin(&self, x: ArrayView2<f32>) -> Result<Array2<f64>, KanokError> {
        check_x(x, Some(self.n_features))?;
        let columns = self.objective.columns();
        let mut out = vec![0.; x.nrows() * columns];
        add_trees(self.used(), x, columns, &mut out);
        Ok(Array2::from_shape_vec((x.nrows(), columns), out).expect("rows x columns values"))
    }

    /// Predicted values `n × 1` for regression, class probabilities `n × K` otherwise.
    pub fn predict(&self, x: ArrayView2<f32>) -> Result<Array2<f64>, KanokError> {
        let mut p = self.margin(x)?;
        self.objective
            .transform(p.as_slice_mut().expect("standard layout"));
        if self.objective != Objective::Binary {
            return Ok(p);
        }
        let p1 = p.column(0);
        Ok(Array2::from_shape_fn((x.nrows(), 2), |(i, k)| {
            if k == 1 { p1[i] } else { 1. - p1[i] }
        }))
    }

    /// Splits on each feature, or their total gain, in the trees predictions use.
    pub fn feature_importances(&self, kind: Importance) -> Array1<f64> {
        let mut out = Array1::zeros(self.n_features);
        let splits = self.used().iter().flatten().filter(|n| n.left.is_some());
        for node in splits {
            out[node.feature as usize] += match kind {
                Importance::Split if node.gain > 0. => 1.,
                Importance::Split => 0.,
                Importance::Gain => f64::from(node.gain),
            };
        }
        out
    }
}

/// Adds each row's tree values to `out` (`rows × columns`).
fn add_trees(trees: &[Vec<Node>], x: ArrayView2<f32>, columns: usize, out: &mut [f64]) {
    const ROWS: usize = 64;
    out.par_chunks_mut(ROWS * columns)
        .zip(x.axis_chunks_iter(Axis(0), ROWS))
        .for_each(|(out, x)| {
            for (tree, column) in trees.iter().zip((0..columns).cycle()) {
                for (row, out) in x.rows().into_iter().zip(out.chunks_exact_mut(columns)) {
                    let mut at = 0;
                    while let Some(left) = tree[at].left {
                        let node = &tree[at];
                        at = left as usize
                            + usize::from(!node.goes_left(row[node.feature as usize]));
                    }
                    out[column] += tree[at].value;
                }
            }
        });
}

impl Params {
    fn check(&self, has_eval: bool) -> Result<(), KanokError> {
        let invalid = |what: String| Err(KanokError::InvalidParameter(what));
        if self.n_estimators == 0 {
            return invalid("n_estimators must be >= 1".into());
        }
        if !(2..=131_072).contains(&self.num_leaves) {
            return invalid(format!(
                "num_leaves must be 2 to 131072, got {}",
                self.num_leaves
            ));
        }
        if self.max_depth == Some(0) {
            return invalid("max_depth must be >= 1, or None for no limit".into());
        }
        if !(2..=65_535).contains(&self.max_bin) {
            return invalid(format!("max_bin must be 2 to 65535, got {}", self.max_bin));
        }
        if self.subsample_for_bin == 0 {
            return invalid("subsample_for_bin must be >= 1".into());
        }
        for (name, v) in [
            ("learning_rate", self.learning_rate),
            ("min_split_gain", self.min_split_gain),
            ("min_child_weight", self.min_child_weight),
            ("reg_alpha", self.reg_alpha),
            ("reg_lambda", self.reg_lambda),
        ] {
            check_non_negative(name, v)?;
        }
        for (name, v) in [
            ("subsample", self.subsample),
            ("colsample_bytree", self.colsample_bytree),
        ] {
            if !(v > 0. && v <= 1.) {
                return invalid(format!("{name} must be in (0, 1], got {v}"));
            }
        }
        for (name, v) in [("cat_smooth", self.cat_smooth), ("cat_l2", self.cat_l2)] {
            check_non_negative(name, v)?;
        }
        if self.data_sample_strategy == Sampling::Goss {
            if !(self.top_rate > 0.
                && self.other_rate > 0.
                && self.top_rate + self.other_rate <= 1.)
            {
                return invalid(format!(
                    "top_rate and other_rate must be > 0 with a sum <= 1, got {} and {}",
                    self.top_rate, self.other_rate
                ));
            }
            if self.subsample < 1. && self.subsample_freq > 0 {
                return invalid("subsample can't be used with GOSS".into());
            }
        }
        if self.max_cat_threshold == 0 {
            return invalid("max_cat_threshold must be >= 1".into());
        }
        if self.early_stopping_round == Some(0) {
            return invalid("early_stopping_round must be >= 1".into());
        }
        if self.early_stopping_round.is_some() && !has_eval {
            return invalid("early_stopping_round needs an evaluation set".into());
        }
        Ok(())
    }
}

/// One generator per 1024 rows, as LightGBM draws rows.
fn block_randoms(n: usize, seed: i32) -> Vec<Random> {
    (0..n.div_ceil(1024))
        .map(|b| Random::new(seed.wrapping_add(b as i32)))
        .collect()
}

/// LightGBM's `GOSSStrategy`, on one block of rows (as lightgbm on one thread).
struct Goss {
    random: Vec<Random>,
    top_rate: f64,
    other_rate: f64,
    /// The first round that samples.
    start: usize,
    bag: Vec<u32>,
    magnitude: Vec<f32>,
}

impl Goss {
    fn new(n: usize, p: &Params, seed: i32) -> Option<Self> {
        (p.data_sample_strategy == Sampling::Goss).then(|| Self {
            random: block_randoms(n, seed),
            top_rate: p.top_rate,
            other_rate: p.other_rate,
            start: (1. / p.learning_rate) as usize,
            bag: Vec::new(),
            magnitude: Vec::new(),
        })
    }

    /// The rows of round `round` (`None` for all), with the gradients of the rows drawn at
    /// random scaled up.
    fn rows(&mut self, round: usize, grads: &mut [Vec<GradPair>]) -> Option<&[u32]> {
        if round < self.start {
            return None;
        }
        let n = grads[0].len();
        self.magnitude.clear();
        self.magnitude.extend((0..n).map(|i| {
            grads
                .iter()
                .fold(0f32, |s, g| s + (g[i][0] * g[i][1]).abs())
        }));
        let cnt = n as i64;
        let top_k = ((cnt as f64 * self.top_rate) as i64).max(1);
        let other_k = (cnt as f64 * self.other_rate) as i64;
        let mut sorted = self.magnitude.clone();
        let (_, &mut threshold, _) =
            sorted.select_nth_unstable_by(top_k as usize - 1, |a, b| b.total_cmp(a));
        let multiply = (cnt - top_k) as f32 / other_k as f32;
        self.bag.clear();
        let mut big = 0;
        for (i, &m) in self.magnitude.iter().enumerate() {
            if m >= threshold {
                self.bag.push(i as u32);
                big += 1;
                continue;
            }
            let sampled = self.bag.len() as i64 - big;
            let need = other_k - sampled;
            let rest = (cnt - i as i64) - (top_k - big);
            let prob = need as f64 / rest as f64;
            if f64::from(self.random[i / 1024].next_float()) < prob {
                self.bag.push(i as u32);
                for g in grads.iter_mut() {
                    g[i][0] *= multiply;
                    g[i][1] *= multiply;
                }
            }
        }
        Some(&self.bag)
    }
}

/// LightGBM's choice of features for each tree (`feature_fraction`).
struct Columns {
    random: Random,
    n: usize,
    count: usize,
}

impl Columns {
    fn new(n: usize, fraction: f64, seed: i32) -> Self {
        let count = if fraction >= 1. {
            n
        } else {
            ((n as f64 * fraction + 0.5) as usize).max(n.min(1))
        };
        let mut columns = Self {
            random: Random::new(seed),
            n,
            count,
        };
        // LightGBM draws once when it is given the data.
        columns.draw();
        columns
    }

    fn draw(&mut self) -> Vec<bool> {
        if self.count >= self.n {
            return vec![true; self.n];
        }
        let mut used = vec![false; self.n];
        for k in self.random.sample(self.n, self.count) {
            used[k] = true;
        }
        used
    }
}

/// LightGBM's bagging: rows are drawn every `freq` rounds, each with probability `fraction`,
/// from a generator per block of 1024 rows.
struct Bagging {
    random: Vec<Random>,
    fraction: f64,
    freq: usize,
    bag: Vec<u32>,
    target: usize,
    first: bool,
}

impl Bagging {
    fn new(n: usize, p: &Params, seed: i32) -> Option<Self> {
        if !(p.subsample < 1. && p.subsample_freq > 0) {
            return None;
        }
        Some(Self {
            random: block_randoms(n, seed),
            fraction: p.subsample,
            freq: p.subsample_freq,
            bag: Vec::new(),
            target: (p.subsample * n as f64) as usize,
            first: true,
        })
    }

    /// The rows of round `round`, redrawn when it is time to.
    fn rows(&mut self, round: usize, n: usize) -> &[u32] {
        if (self.target < n && round.is_multiple_of(self.freq)) || self.first {
            self.first = false;
            self.bag.clear();
            for i in 0..n {
                if f64::from(self.random[i / 1024].next_float()) < self.fraction {
                    self.bag.push(i as u32);
                }
            }
            self.target = self.bag.len();
        }
        &self.bag
    }
}

#[allow(clippy::too_many_arguments)]
fn train(
    objective: Objective,
    x: ArrayView2<f32>,
    y: &[f32],
    sample_weight: Option<ArrayView1<f64>>,
    eval: Option<(ArrayView2<f32>, Vec<f32>)>,
    p: &Params,
) -> Result<LgbmModel, KanokError> {
    p.check(eval.is_some())?;
    check_rows(x, y)?;
    check_x(x, None)?;
    if x.nrows() > i32::MAX as usize {
        return Err(KanokError::InvalidInput("X has too many samples".into()));
    }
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
    let mut categorical = vec![false; x.ncols()];
    for &f in &p.categorical_feature {
        if f >= x.ncols() {
            return Err(KanokError::InvalidParameter(format!(
                "categorical_feature {f} is out of range for {} features",
                x.ncols()
            )));
        }
        categorical[f] = true;
    }
    let seeds = Seeds::new(p.random_state);
    let data = Dataset::new(
        x,
        &BinParams {
            max_bin: p.max_bin,
            min_data_in_bin: MIN_DATA_IN_BIN,
            min_data_in_leaf: p.min_child_samples,
            sample: p.subsample_for_bin,
            seed: seeds.data,
        },
        &categorical,
    );
    let (init, need_train) = objective.init(y, w);
    let init: Vec<f64> = init
        .into_iter()
        .map(|v| if v.abs() > EPSILON { v } else { 0. })
        .collect();

    let mut scores = init.repeat(n);
    // The first round's trees carry the starting scores.
    let mut eval_scores = vec![0.; eval.as_ref().map_or(0, |e| e.1.len()) * columns];
    let mut grads: Vec<Vec<GradPair>> = vec![vec![[0.; 2]; n]; columns];
    let mut bagging = Bagging::new(n, p, seeds.bagging);
    let mut goss = Goss::new(n, p, seeds.bagging);
    let mut sampler = Columns::new(data.n_inner(), p.colsample_bytree, seeds.feature_fraction);
    let mut work: Vec<Workspace> = (0..columns).map(|_| Workspace::default()).collect();
    let mut model = LgbmModel {
        objective,
        n_features: x.ncols(),
        trees: Vec::with_capacity(p.n_estimators * columns),
        eval_loss: Vec::new(),
        best_iteration: None,
    };
    let mut best = None::<(usize, f64)>;
    for round in 0..p.n_estimators {
        objective.gradients(&scores, y, w, &mut grads);
        let mut bag = bagging.as_mut().map(|b| b.rows(round, n).to_vec());
        if let Some(goss) = &mut goss {
            bag = goss.rows(round, &mut grads).map(<[u32]>::to_vec);
        }
        // The features of each tree, drawn in LightGBM's order; then the trees of the round,
        // which all start from the same gradients, grown side by side.
        let used: Vec<Option<Vec<bool>>> = (0..columns)
            .map(|c| (need_train[c] && data.n_inner() > 0).then(|| sampler.draw()))
            .collect();
        let grown: Vec<Option<grow::Result>> = work
            .par_iter_mut()
            .zip(&grads)
            .zip(&used)
            .map(|((work, grads), used)| {
                let used = used.as_ref()?;
                Some(grow::grow(&data, grads, bag.as_deref(), used, p, work))
            })
            .collect();
        let mut grew = false;
        for (column, grown) in grown.into_iter().enumerate() {
            let mut tree = None;
            if let Some((mut grown, leaf_rows)) = grown
                && grown.leaves.len() > 1
            {
                shrink(&mut grown, p.learning_rate);
                match &bag {
                    None => {
                        add_by_leaf(&grown, &leaf_rows, column, columns, &mut scores);
                    }
                    Some(_) => add_by_bins(&grown, &data, column, columns, &mut scores),
                }
                if round == 0 && init[column] != 0. {
                    add_bias(&mut grown, init[column]);
                }
                tree = Some(nodes(&grown, &data));
            }
            let tree = tree.unwrap_or_else(|| {
                // A tree that couldn't split adds the starting score once, then nothing.
                let value = if round == 0 { init[column] } else { 0. };
                vec![leaf_node(value, n as u32)]
            });
            grew |= tree.len() > 1;
            model.trees.push(tree);
        }
        if !grew {
            if round > 0 {
                model.trees.truncate(round * columns);
            }
            model.best_iteration = None;
            break;
        }
        let Some((x_eval, y_eval)) = &eval else {
            continue;
        };
        add_trees(
            &model.trees[round * columns..],
            *x_eval,
            columns,
            &mut eval_scores,
        );
        let loss = objective.loss(&eval_scores, y_eval);
        model.eval_loss.push(loss);
        let Some(patience) = p.early_stopping_round else {
            continue;
        };
        match best {
            Some((_, b)) if loss >= b => {}
            _ => best = Some((round, loss)),
        }
        let best_round = best.expect("set above").0;
        model.best_iteration = Some(best_round);
        if round - best_round >= patience {
            break;
        }
    }
    // As lightgbm keeps them: the trees after the best round are dropped.
    if let Some(best) = model.best_iteration {
        model.trees.truncate((best + 1) * columns);
    }
    Ok(model)
}

/// Multiplies a tree's values by the learning rate, as LightGBM's `Tree::Shrinkage`.
fn shrink(tree: &mut Grown, rate: f64) {
    for leaf in &mut tree.leaves {
        leaf.value = round_to_zero(leaf.value * rate);
    }
    for inner in &mut tree.inner {
        inner.value = round_to_zero(inner.value * rate);
    }
}

fn add_bias(tree: &mut Grown, bias: f64) {
    for leaf in &mut tree.leaves {
        leaf.value = round_to_zero(leaf.value + bias);
    }
    for inner in &mut tree.inner {
        inner.value = round_to_zero(inner.value + bias);
    }
}

/// LightGBM's `MaybeRoundToZero`.
fn round_to_zero(v: f64) -> f64 {
    if v.abs() > bins::ZERO { v } else { 0. }
}

/// Adds each leaf's value to the scores of its rows.
fn add_by_leaf(
    tree: &Grown,
    leaf_rows: &[&[u32]],
    column: usize,
    columns: usize,
    scores: &mut [f64],
) {
    /// The scores, written by several threads at rows that no two of them share.
    struct Shared(*mut f64);
    // SAFETY: every row is in exactly one leaf, so no score is written twice.
    unsafe impl Sync for Shared {}
    let n = scores.len();
    let out = Shared(scores.as_mut_ptr());
    let out = &out;
    tree.leaves
        .par_iter()
        .zip(leaf_rows)
        .flat_map(|(leaf, rows)| rows.par_chunks(1 << 14).map(move |r| (leaf.value, r)))
        .for_each(|(value, rows)| {
            for &row in rows {
                let at = row as usize * columns + column;
                assert!(at < n);
                // SAFETY: in bounds (above), and no other thread writes this row (see `Shared`).
                unsafe { *out.0.add(at) += value };
            }
        });
}

/// Adds the tree's value to every training row's score, finding the leaves from the bins.
fn add_by_bins(tree: &Grown, data: &Dataset, column: usize, columns: usize, scores: &mut [f64]) {
    scores
        .par_chunks_mut(columns)
        .with_min_len(4096)
        .enumerate()
        .for_each(|(row, score)| {
            let mut at = 0i32;
            while at >= 0 {
                let node = &tree.inner[at as usize];
                let mapper = data.mapper(node.inner);
                let bin = data.code(node.inner, row);
                let left = if !node.left_bins.is_empty() {
                    node.left_bins[bin]
                } else if mapper.missing == Missing::NaN && bin == mapper.num_bin - 1 {
                    node.default_left
                } else {
                    bin as u32 <= node.threshold_bin
                };
                at = if left { node.left } else { node.right };
            }
            score[column] += tree.leaves[!at as usize].value;
        });
}

fn leaf_node(value: f64, count: u32) -> Node {
    Node {
        left: None,
        feature: 0,
        threshold: 0.,
        default_left: false,
        missing: Missing::None,
        categories: None,
        value,
        gain: 0.,
        count,
        weight: 0.,
    }
}

/// The tree as nodes with each node's children next to each other.
fn nodes(tree: &Grown, data: &Dataset) -> Vec<Node> {
    fn categories(data: &Dataset, inner: &grow::Inner) -> Option<Vec<i32>> {
        if inner.left_bins.is_empty() {
            return None;
        }
        let mapper = data.mapper(inner.inner);
        let mut c: Vec<i32> = (inner.left_bins.iter().enumerate())
            .filter(|(_, l)| **l)
            .map(|(b, _)| mapper.categories[b])
            .collect();
        c.sort_unstable();
        Some(c)
    }
    fn fill(tree: &Grown, data: &Dataset, child: i32, at: usize, out: &mut Vec<Node>) {
        if child < 0 {
            let leaf = &tree.leaves[!child as usize];
            out[at] = Node {
                weight: leaf.weight,
                ..leaf_node(leaf.value, leaf.count)
            };
            return;
        }
        let inner = &tree.inner[child as usize];
        let left = out.len();
        out.push(leaf_node(0., 0));
        out.push(leaf_node(0., 0));
        out[at] = Node {
            left: Some(left as u32),
            feature: inner.feature as u32,
            threshold: inner.threshold,
            default_left: inner.default_left,
            missing: inner.missing,
            categories: categories(data, inner),
            value: inner.value,
            gain: inner.gain,
            count: inner.count,
            weight: inner.weight,
        };
        fill(tree, data, inner.left, left, out);
        fill(tree, data, inner.right, left + 1, out);
    }
    let mut out = vec![leaf_node(0., 0)];
    fill(
        tree,
        data,
        if tree.inner.is_empty() { -1 } else { 0 },
        0,
        &mut out,
    );
    out
}

#[cfg(test)]
mod tests;
