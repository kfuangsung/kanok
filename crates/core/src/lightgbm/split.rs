//! The best split of a leaf on one feature, from its histogram, as LightGBM's
//! `FeatureHistogram::FindBestThresholdSequentially` finds it.

use super::Missing;
use super::Params;
use super::bins::Mapper;
use crate::xgboost::histogram::Sum;

/// LightGBM's `kEpsilon`, added to sums of second derivatives.
pub(super) const EPSILON: f64 = 1e-15f32 as f64;

/// A leaf's sums, as LightGBM keeps them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct LeafSums {
    pub g: f64,
    pub h: f64,
    pub n: u32,
}

/// The best split found so far.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Split {
    /// How much better than not splitting; −∞ for none.
    pub gain: f64,
    /// Inner feature, `usize::MAX` for none.
    pub feature: usize,
    /// Bins up to this one go left.
    pub threshold: u32,
    pub default_left: bool,
    pub left: LeafSums,
    pub right: LeafSums,
    pub left_output: f64,
    pub right_output: f64,
}

impl Split {
    pub const NONE: Self = Self {
        gain: f64::NEG_INFINITY,
        feature: usize::MAX,
        threshold: 0,
        default_left: true,
        left: LeafSums { g: 0., h: 0., n: 0 },
        right: LeafSums { g: 0., h: 0., n: 0 },
        left_output: 0.,
        right_output: 0.,
    };

    /// LightGBM's order: the larger gain, then the smaller feature.
    pub fn better_than(&self, other: &Self) -> bool {
        if self.gain != other.gain {
            self.gain > other.gain
        } else {
            self.feature < other.feature
        }
    }
}

/// `s` moved towards zero by `l1`.
fn threshold_l1(s: f64, l1: f64) -> f64 {
    let sign = f64::from(i8::from(s > 0.) - i8::from(s < 0.));
    sign * (s.abs() - l1).max(0.)
}

/// The best value of a leaf.
pub(super) fn leaf_output(g: f64, h: f64, p: &Params) -> f64 {
    let (l1, l2) = (p.reg_alpha, p.reg_lambda);
    if l1 > 0. {
        -threshold_l1(g, l1) / (h + l2)
    } else {
        -g / (h + l2)
    }
}

/// The root's value: LightGBM always thresholds it.
pub(super) fn root_output(g: f64, h: f64, p: &Params) -> f64 {
    let (l1, l2) = (p.reg_alpha, p.reg_lambda);
    -threshold_l1(g, l1) / (h + l2)
}

fn leaf_gain(g: f64, h: f64, p: &Params) -> f64 {
    let (l1, l2) = (p.reg_alpha, p.reg_lambda);
    let g = if l1 > 0. { threshold_l1(g, l1) } else { g };
    g * g / (h + l2)
}

/// LightGBM's `RoundInt`.
fn round_int(x: f64) -> i64 {
    (x + 0.5) as i32 as i64
}

/// What every scan of a leaf shares.
struct Scan<'a> {
    hist: &'a [Sum],
    num_bin: usize,
    sum_g: f64,
    /// The leaf's sum of second derivatives, plus 2ε.
    sum_h: f64,
    n: i64,
    cnt_factor: f64,
    min_gain_shift: f64,
    min_data: i64,
    min_hess: f64,
    p: &'a Params,
}

/// The best of one scan.
struct Found {
    gain: f64,
    left_n: i64,
    left_g: f64,
    left_h: f64,
    threshold: u32,
}

impl Scan<'_> {
    fn count(&self, h: f64) -> i64 {
        round_int(h * self.cnt_factor)
    }

    fn gains(&self, left_g: f64, left_h: f64, right_g: f64, right_h: f64) -> f64 {
        leaf_gain(left_g, left_h, self.p) + leaf_gain(right_g, right_h, self.p)
    }

    /// From the last bin down; missing values go left when `na` (their bin is skipped).
    fn reverse(&self, na: bool, splittable: &mut bool) -> Option<Found> {
        let (mut right_g, mut right_h, mut right_n) = (0., EPSILON, 0);
        let mut best: Option<Found> = None;
        for t in (1..self.num_bin - usize::from(na)).rev() {
            let [g, h] = self.hist[t];
            right_g += g;
            right_h += h;
            right_n += self.count(h);
            if right_n < self.min_data || right_h < self.min_hess {
                continue;
            }
            let left_n = self.n - right_n;
            if left_n < self.min_data {
                break;
            }
            let left_h = self.sum_h - right_h;
            if left_h < self.min_hess {
                break;
            }
            let left_g = self.sum_g - right_g;
            let gain = self.gains(left_g, left_h, right_g, right_h);
            if gain <= self.min_gain_shift {
                continue;
            }
            *splittable = true;
            if best.as_ref().is_none_or(|b| gain > b.gain) {
                best = Some(Found {
                    gain,
                    left_n,
                    left_g,
                    left_h,
                    threshold: (t - 1) as u32,
                });
            }
        }
        best
    }

    /// From the first bin up, with missing values (the last bin) on the right. `offset`: the
    /// first bin isn't in LightGBM's histogram, so its sums are the leaf's minus the others'.
    fn forward(&self, offset: bool, splittable: &mut bool) -> Option<Found> {
        let (mut left_g, mut left_h, mut left_n) = (0., EPSILON, 0);
        let mut first = 0;
        if offset {
            (left_g, left_h, left_n) = (self.sum_g, self.sum_h - EPSILON, self.n);
            for &[g, h] in &self.hist[1..self.num_bin] {
                left_g -= g;
                left_h -= h;
                left_n -= self.count(h);
            }
            first = 1;
        }
        let mut best: Option<Found> = None;
        // The split after bin `t`; with `offset`, the one after the first bin needs no adding.
        for t in 0..self.num_bin - 1 {
            if t >= first {
                let [g, h] = self.hist[t];
                left_g += g;
                left_h += h;
                left_n += self.count(h);
            }
            if left_n < self.min_data || left_h < self.min_hess {
                continue;
            }
            let right_n = self.n - left_n;
            if right_n < self.min_data {
                break;
            }
            let right_h = self.sum_h - left_h;
            if right_h < self.min_hess {
                break;
            }
            let right_g = self.sum_g - left_g;
            let gain = self.gains(left_g, left_h, right_g, right_h);
            if gain <= self.min_gain_shift {
                continue;
            }
            *splittable = true;
            if best.as_ref().is_none_or(|b| gain > b.gain) {
                best = Some(Found {
                    gain,
                    left_n,
                    left_g,
                    left_h,
                    threshold: t as u32,
                });
            }
        }
        best
    }

    /// Keeps `found` if it beats what `out` has (LightGBM compares with the shift added back).
    fn keep(&self, found: Option<Found>, default_left: bool, feature: usize, out: &mut Split) {
        let Some(f) = found else { return };
        if f.gain.is_nan() || f.gain <= out.gain + self.min_gain_shift {
            return;
        }
        let right_g = self.sum_g - f.left_g;
        let right_h = self.sum_h - f.left_h;
        *out = Split {
            gain: f.gain - self.min_gain_shift,
            feature,
            threshold: f.threshold,
            default_left,
            left: LeafSums {
                g: f.left_g,
                h: f.left_h - EPSILON,
                n: f.left_n as u32,
            },
            right: LeafSums {
                g: right_g,
                h: right_h - EPSILON,
                n: (self.n - f.left_n) as u32,
            },
            left_output: leaf_output(f.left_g, f.left_h, self.p),
            right_output: leaf_output(right_g, right_h, self.p),
        };
    }
}

/// The best split of a leaf on a numerical feature. Returns it (gain −∞ if none) and whether any
/// split was good enough, which decides if the leaf's children look at the feature again.
pub(super) fn numerical(
    feature: usize,
    hist: &[Sum],
    mapper: &Mapper,
    leaf: LeafSums,
    p: &Params,
) -> (Split, bool) {
    let sum_h = leaf.h + 2. * EPSILON;
    let n = i64::from(leaf.n);
    let scan = Scan {
        hist,
        num_bin: mapper.num_bin,
        sum_g: leaf.g,
        sum_h,
        n,
        cnt_factor: n as f64 / sum_h,
        min_gain_shift: leaf_gain(leaf.g, sum_h, p) + p.min_split_gain,
        min_data: p.min_child_samples as i64,
        min_hess: p.min_child_weight,
        p,
    };
    let mut out = Split {
        feature,
        ..Split::NONE
    };
    let mut splittable = false;
    match mapper.missing {
        Missing::NaN if mapper.num_bin > 2 => {
            let found = scan.reverse(true, &mut splittable);
            scan.keep(found, true, feature, &mut out);
            let found = scan.forward(mapper.most_freq_bin == 0, &mut splittable);
            scan.keep(found, false, feature, &mut out);
        }
        Missing::NaN => {
            let found = scan.reverse(false, &mut splittable);
            scan.keep(found, true, feature, &mut out);
            out.default_left = false;
        }
        Missing::None => {
            let found = scan.reverse(false, &mut splittable);
            scan.keep(found, true, feature, &mut out);
        }
    }
    (out, splittable)
}
