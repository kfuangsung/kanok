//! Finding the best split of a node (scikit-learn's `BestSplitter`).
//!
//! For each candidate feature: sort the node's samples by that feature, then
//! sweep a split position through the sorted order, keeping running
//! statistics in the [`Criterion`]. A position is a candidate only between two
//! distinct values (more than [`FEATURE_THRESHOLD`] apart) that leave at least
//! `min_samples_leaf` samples on each side. The threshold is the midpoint of
//! those two values.

use ndarray::ArrayView2;
use rayon::prelude::*;

use super::criterion::Criterion;
use crate::rng::Rng;

/// Feature values closer than this count as equal (scikit-learn's value).
pub(crate) const FEATURE_THRESHOLD: f64 = 1e-7;

/// Below this many (samples × features) a node is split on one thread: for
/// small nodes, handing work to rayon costs more than it saves.
const PARALLEL_WORK: usize = 64 * 1024;

/// The chosen split of a node.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SplitRecord {
    pub feature: usize,
    pub threshold: f64,
    /// Number of samples going left.
    pub pos: usize,
    pub impurity_left: f64,
    pub impurity_right: f64,
    /// Weighted impurity decrease, as a fraction of the whole training set.
    pub improvement: f64,
}

/// The best position found for one feature.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    proxy: f64,
    pos: usize,
    threshold: f64,
}

/// Reusable per-thread buffers: `(value, sample)` pairs and the sorted samples.
#[derive(Default)]
struct Scratch {
    pairs: Vec<(f32, u32)>,
    order: Vec<u32>,
}

pub(crate) struct Splitter<'a> {
    /// Features × samples (the transpose of X), so one feature's values are contiguous.
    xt: ArrayView2<'a, f32>,
    min_samples_leaf: usize,
    max_features: usize,
    /// Total weight of the training set, to scale the improvement.
    weighted_n_samples: f64,
    parallel: bool,
    rng: Rng,
    scratch: Scratch,
    /// Feature indices, partially shuffled when drawing features at random.
    features: Vec<usize>,
}

impl<'a> Splitter<'a> {
    pub fn new(
        xt: ArrayView2<'a, f32>,
        min_samples_leaf: usize,
        max_features: usize,
        weighted_n_samples: f64,
        parallel: bool,
        seed: u64,
    ) -> Self {
        Self {
            xt,
            min_samples_leaf,
            max_features,
            weighted_n_samples,
            parallel,
            rng: Rng::new(seed),
            scratch: Scratch::default(),
            features: (0..xt.nrows()).collect(),
        }
    }

    /// Finds the best split of the node holding `samples` and partitions
    /// `samples` into left then right (order within each side kept).
    ///
    /// `crit` must be initialized on this node, with `impurity` its impurity.
    /// `constant[f]` marks features known to be constant in this node; newly
    /// found ones are added. Returns `None` when no valid split exists.
    pub fn split<C: Criterion>(
        &mut self,
        samples: &mut [u32],
        crit: &mut C,
        impurity: f64,
        constant: &mut [bool],
    ) -> Option<SplitRecord> {
        let candidates = self.draw_features(samples, constant);
        let best = self.best_candidate(&candidates, samples, crit)?;
        let (feature, cand) = best;

        // Partition: left samples first, then right, each in their current order.
        let row = self.xt.row(feature);
        let row = row.as_slice().expect("xt is contiguous");
        let order = &mut self.scratch.order;
        order.clear();
        order.extend(
            samples
                .iter()
                .filter(|&&s| f64::from(row[s as usize]) <= cand.threshold),
        );
        debug_assert_eq!(order.len(), cand.pos);
        order.extend(
            samples
                .iter()
                .filter(|&&s| f64::from(row[s as usize]) > cand.threshold),
        );
        samples.copy_from_slice(order);

        crit.reset();
        crit.update(samples, cand.pos);
        let (impurity_left, impurity_right) = crit.children_impurity(samples);
        let wn = crit.weighted_n_node();
        let improvement = (wn / self.weighted_n_samples)
            * (impurity
                - crit.weighted_n_right() / wn * impurity_right
                - crit.weighted_n_left() / wn * impurity_left);
        Some(SplitRecord {
            feature,
            threshold: cand.threshold,
            pos: cand.pos,
            impurity_left,
            impurity_right,
            improvement,
        })
    }

    /// The features to evaluate at this node, in draw order.
    ///
    /// Follows scikit-learn's rule: draw features without replacement until
    /// `max_features` have been visited, counting constant ones, but keep going
    /// while every feature visited so far was constant. With `max_features`
    /// covering all features, they are taken in index order (no randomness).
    fn draw_features(&mut self, samples: &[u32], constant: &mut [bool]) -> Vec<usize> {
        let d = self.features.len();
        let all = self.max_features >= d;
        let mut chosen = Vec::with_capacity(self.max_features.min(d));
        let (mut visited, mut n_constant, mut remaining) = (0, 0, d);
        while remaining > 0 && (visited < self.max_features || visited <= n_constant) {
            visited += 1;
            let f = if all {
                d - remaining
            } else {
                let j = self.rng.below(remaining);
                self.features.swap(j, remaining - 1);
                self.features[remaining - 1]
            };
            remaining -= 1;
            if constant[f] || self.is_constant(f, samples) {
                constant[f] = true;
                n_constant += 1;
            } else {
                chosen.push(f);
            }
        }
        chosen
    }

    fn is_constant(&self, feature: usize, samples: &[u32]) -> bool {
        let row = self.xt.row(feature);
        let row = row.as_slice().expect("xt is contiguous");
        let (lo, hi) = samples
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &s| {
                let v = row[s as usize];
                (lo.min(v), hi.max(v))
            });
        f64::from(hi) <= f64::from(lo) + FEATURE_THRESHOLD
    }

    /// Best `(feature, candidate)` over `features`: the highest proxy, ties
    /// going to the feature drawn first (the same answer on any number of threads).
    fn best_candidate<C: Criterion>(
        &mut self,
        features: &[usize],
        samples: &[u32],
        crit: &C,
    ) -> Option<(usize, Candidate)> {
        let msl = self.min_samples_leaf;
        let xt = self.xt;
        let eval = |f: usize, c: &mut C, s: &mut Scratch| {
            let row = xt.row(f);
            evaluate_feature(
                row.as_slice().expect("xt is contiguous"),
                samples,
                c,
                s,
                msl,
            )
        };
        let better = |a: Option<(usize, usize, Candidate)>,
                      b: Option<(usize, usize, Candidate)>| match (a, b) {
            (Some(x), Some(y)) => {
                if y.2.proxy > x.2.proxy || (y.2.proxy == x.2.proxy && y.0 < x.0) {
                    Some(y)
                } else {
                    Some(x)
                }
            }
            (x, None) => x,
            (None, y) => y,
        };

        let best = if self.parallel
            && features.len() > 1
            && samples.len() * features.len() >= PARALLEL_WORK
        {
            features
                .par_iter()
                .enumerate()
                .map_init(
                    || (crit.clone(), Scratch::default()),
                    |(c, s), (i, &f)| eval(f, c, s).map(|cand| (i, f, cand)),
                )
                .reduce(|| None, better)
        } else {
            let mut c = crit.clone();
            let mut best = None;
            for (i, &f) in features.iter().enumerate() {
                best = better(
                    best,
                    eval(f, &mut c, &mut self.scratch).map(|cand| (i, f, cand)),
                );
            }
            best
        };
        best.map(|(_, f, cand)| (f, cand))
    }
}

/// Sorts the node's samples by one feature and sweeps the split position.
fn evaluate_feature<C: Criterion>(
    row: &[f32],
    samples: &[u32],
    crit: &mut C,
    s: &mut Scratch,
    min_samples_leaf: usize,
) -> Option<Candidate> {
    s.pairs.clear();
    s.pairs
        .extend(samples.iter().map(|&i| (row[i as usize], i)));
    s.pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    s.order.clear();
    s.order.extend(s.pairs.iter().map(|&(_, i)| i));
    let values = &s.pairs;
    let n = values.len();

    crit.reset();
    let mut best: Option<Candidate> = None;
    let mut p = 0;
    loop {
        // Next position between two distinct values.
        p += 1;
        while p < n && f64::from(values[p].0) <= f64::from(values[p - 1].0) + FEATURE_THRESHOLD {
            p += 1;
        }
        if p >= n {
            break;
        }
        if p < min_samples_leaf || n - p < min_samples_leaf {
            continue;
        }
        crit.update(&s.order, p);
        let proxy = crit.proxy_improvement();
        if best.is_none_or(|b| proxy > b.proxy) {
            best = Some(Candidate {
                proxy,
                pos: p,
                threshold: f64::from(values[p - 1].0) / 2. + f64::from(values[p].0) / 2.,
            });
        }
    }
    best
}
