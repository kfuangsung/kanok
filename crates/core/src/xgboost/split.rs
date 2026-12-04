//! The best split of a node, from its histograms.

use super::Params;
use super::histogram::Sum;

/// XGBoost's smallest gain of a split.
const MIN_GAIN: f32 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Split {
    pub gain: f32,
    pub feature: usize,
    /// How many of the feature's bins go left.
    pub left_bins: usize,
    pub threshold: f32,
    pub default_left: bool,
    pub left: Sum,
    pub right: Sum,
}

impl Split {
    /// No split yet.
    pub const NONE: Self = Self {
        gain: 0.,
        feature: 0,
        left_bins: 0,
        threshold: 0.,
        default_left: false,
        left: [0.; 2],
        right: [0.; 2],
    };

    pub fn is_valid(&self, p: &Params) -> bool {
        self.gain > MIN_GAIN && self.gain >= p.gamma
    }

    /// Keeps the better of two; `other` is of a later feature, so a tie changes nothing.
    pub fn keep_best(&mut self, other: &Self) {
        if other.gain > self.gain {
            *self = *other;
        }
    }
}

fn shrink(g: f64, alpha: f32) -> f64 {
    let alpha = f64::from(alpha);
    if g > alpha {
        g - alpha
    } else if g < -alpha {
        g + alpha
    } else {
        0.
    }
}

/// The best value of a leaf.
pub(super) fn weight(s: Sum, p: &Params) -> f32 {
    if s[1] <= 0. {
        return 0.;
    }
    (-shrink(s[0], p.reg_alpha) / (s[1] + f64::from(p.reg_lambda))) as f32
}

/// How much that value lowers the loss (twice as much). Rounded like XGBoost's.
pub(super) fn gain(s: Sum, p: &Params) -> f32 {
    if s[1] <= 0. {
        return 0.;
    }
    let w = weight(s, p);
    let penalty = f64::from(p.reg_alpha) * f64::from(w.abs());
    -(2. * s[0] * f64::from(w) + (s[1] + f64::from(p.reg_lambda)) * f64::from(w * w) + 2. * penalty)
        as f32
}

/// Looks for a better split than `best` on one feature. `hist` has a sum per bin, and `missing`
/// the sum of the rows without a value, if the feature can have those.
pub(super) fn search(
    feature: usize,
    (hist, missing, cuts): (&[Sum], Option<Sum>, &[f32]),
    (sum, node_gain): (Sum, f32),
    p: &Params,
    best: &mut Split,
) {
    let min = f64::from(p.min_child_weight);
    let mut consider = |left: Sum, right: Sum, left_bins: usize, default_left: bool| {
        if !(left[1] > 0. && right[1] > 0. && left[1] >= min && right[1] >= min) {
            return;
        }
        let gain = gain(left, p) + gain(right, p) - node_gain;
        if gain > best.gain && gain.is_finite() {
            *best = Split {
                gain,
                feature,
                left_bins,
                threshold: match left_bins {
                    0 => f32::NEG_INFINITY,
                    n => cuts[n - 1],
                },
                default_left,
                left,
                right,
            };
        }
    };
    let bins = hist.len();
    let has_missing = missing.is_some_and(|m| m[1] != 0.);
    // Missing values on the right. With none, the last cut would leave nothing there.
    let mut left = [0.; 2];
    for (i, h) in hist
        .iter()
        .enumerate()
        .take(bins - usize::from(!has_missing))
    {
        left = [left[0] + h[0], left[1] + h[1]];
        consider(left, [sum[0] - left[0], sum[1] - left[1]], i + 1, false);
    }
    if has_missing {
        let mut right = [0.; 2];
        for (i, h) in hist.iter().enumerate().rev() {
            right = [right[0] + h[0], right[1] + h[1]];
            consider([sum[0] - right[0], sum[1] - right[1]], right, i, true);
        }
    }
}
