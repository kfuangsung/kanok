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
    /// For a categorical feature, the bins that go left (all others go right).
    pub cats: Vec<u32>,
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
        cats: Vec::new(),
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
    output_with(g, h, p.reg_alpha, p.reg_lambda)
}

fn output_with(g: f64, h: f64, l1: f64, l2: f64) -> f64 {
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
    gain_with(g, h, p.reg_alpha, p.reg_lambda)
}

fn gain_with(g: f64, h: f64, l1: f64, l2: f64) -> f64 {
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
            if g == 0. && h == 0. && best.is_some() {
                // An empty bin after one that was kept changes nothing: the same gain can't
                // beat it.
                continue;
            }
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
                if g == 0. && h == 0. && best.is_some() {
                    continue;
                }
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
            cats: Vec::new(),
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

/// The best split of a leaf on a categorical feature, as LightGBM's
/// `FindBestThresholdCategoricalInner` finds it: one category against the rest for features with
/// at most `max_cat_to_onehot` bins, otherwise a prefix of the categories sorted by their mean
/// gradient, from either end. Bin 0 (missing and rare values) always goes right.
pub(super) fn categorical(
    feature: usize,
    hist: &[Sum],
    mapper: &Mapper,
    leaf: LeafSums,
    p: &Params,
) -> (Split, bool) {
    let (sum_g, sum_h) = (leaf.g, leaf.h + 2. * EPSILON);
    let n = i64::from(leaf.n);
    let cnt_factor = n as f64 / sum_h;
    let count = |h: f64| round_int(h * cnt_factor);
    let min_gain_shift = leaf_gain(sum_g, sum_h, p) + p.min_split_gain;
    let (min_data, min_hess) = (p.min_child_samples as i64, p.min_child_weight);
    let (l1, mut l2) = (p.reg_alpha, p.reg_lambda);
    let gains = |lg: f64, lh: f64, rg: f64, rh: f64, l2: f64| {
        gain_with(lg, lh, l1, l2) + gain_with(rg, rh, l1, l2)
    };
    let num_bin = mapper.num_bin;
    let mut splittable = false;
    // The best gain, the left side's sums and how it is chosen.
    let mut best_gain = f64::NEG_INFINITY;
    let (mut best_g, mut best_h, mut best_n) = (0., 0., 0);
    let mut cats = Vec::new();
    if num_bin <= p.max_cat_to_onehot {
        for (t, &[g, h]) in hist.iter().enumerate().take(num_bin).skip(1) {
            let cnt = count(h);
            if cnt < min_data || h < min_hess {
                continue;
            }
            let other_n = n - cnt;
            if other_n < min_data {
                continue;
            }
            let other_h = sum_h - h - EPSILON;
            if other_h < min_hess {
                continue;
            }
            let gain = gains(sum_g - g, other_h, g, h + EPSILON, l2);
            if gain <= min_gain_shift {
                continue;
            }
            splittable = true;
            if gain > best_gain {
                (best_gain, best_g, best_h, best_n) = (gain, g, h + EPSILON, cnt);
                cats = vec![t as u32];
            }
        }
    } else {
        let mut sorted: Vec<usize> = (1..num_bin)
            .filter(|&t| count(hist[t][1]) as f64 >= p.cat_smooth)
            .collect();
        let used = sorted.len();
        l2 += p.cat_l2;
        let ctr = |t: usize| hist[t][0] / (hist[t][1] + p.cat_smooth);
        stable_sort(&mut sorted, |a, b| ctr(a) < ctr(b));
        let max_num_cat = p.max_cat_threshold.min(used.div_ceil(2));
        let mut best: Option<(bool, usize)> = None;
        for forward in [true, false] {
            let (mut left_g, mut left_h, mut left_n) = (0., EPSILON, 0);
            let mut group = 0;
            for i in 0..used.min(max_num_cat) {
                let t = if forward {
                    sorted[i]
                } else {
                    sorted[used - 1 - i]
                };
                let [g, h] = hist[t];
                let cnt = count(h);
                left_g += g;
                left_h += h;
                left_n += cnt;
                group += cnt;
                if left_n < min_data || left_h < min_hess {
                    continue;
                }
                let right_n = n - left_n;
                if right_n < min_data || right_n < p.min_data_per_group as i64 {
                    break;
                }
                let right_h = sum_h - left_h;
                if right_h < min_hess {
                    break;
                }
                if group < p.min_data_per_group as i64 {
                    continue;
                }
                group = 0;
                let gain = gains(left_g, left_h, sum_g - left_g, right_h, l2);
                if gain <= min_gain_shift {
                    continue;
                }
                splittable = true;
                if gain > best_gain {
                    (best_gain, best_g, best_h, best_n) = (gain, left_g, left_h, left_n);
                    best = Some((forward, i));
                }
            }
        }
        if let Some((forward, last)) = best {
            cats = (0..=last)
                .map(|i| {
                    (if forward {
                        sorted[i]
                    } else {
                        sorted[used - 1 - i]
                    }) as u32
                })
                .collect();
        }
    }
    let mut out = Split {
        feature,
        default_left: false,
        ..Split::NONE
    };
    if splittable {
        let (right_g, right_h) = (sum_g - best_g, sum_h - best_h);
        out = Split {
            gain: best_gain - min_gain_shift,
            feature,
            threshold: 0,
            default_left: false,
            left: LeafSums {
                g: best_g,
                h: best_h - EPSILON,
                n: best_n as u32,
            },
            right: LeafSums {
                g: right_g,
                h: right_h - EPSILON,
                n: (n - best_n) as u32,
            },
            left_output: output_with(best_g, best_h, l1, l2),
            right_output: output_with(right_g, right_h, l1, l2),
            cats,
        };
    }
    (out, splittable)
}

/// `std::stable_sort` as libstdc++ does it (merge sort with a buffer: runs of 7 sorted by
/// insertion, merged in pairs, and the two halves merged last). With a strict order any stable sort
/// gives the same result; this one also gives LightGBM's where `less` isn't one (NaN keys).
fn stable_sort(v: &mut [usize], less: impl Fn(usize, usize) -> bool) {
    let len = v.len();
    if len == 0 {
        return;
    }
    let half = len.div_ceil(2);
    let mut buffer = vec![0; half];
    let (first, second) = v.split_at_mut(half);
    merge_sort_with_buffer(first, &mut buffer, &less);
    merge_sort_with_buffer(second, &mut buffer, &less);
    let (len1, len2) = (half, len - half);
    if len1 <= len2 {
        // Forward: the first half goes to the buffer.
        buffer[..len1].copy_from_slice(&v[..len1]);
        let (mut i, mut j, mut out) = (0, len1, 0);
        while i < len1 && j < len {
            if less(v[j], buffer[i]) {
                v[out] = v[j];
                j += 1;
            } else {
                v[out] = buffer[i];
                i += 1;
            }
            out += 1;
        }
        v[out..out + len1 - i].copy_from_slice(&buffer[i..len1]);
    } else {
        // Backward: the second half goes to the buffer.
        buffer[..len2].copy_from_slice(&v[len1..]);
        if len2 == 0 {
            return;
        }
        let (mut last1, mut last2, mut result) = (len1 - 1, len2 - 1, len);
        loop {
            result -= 1;
            if less(buffer[last2], v[last1]) {
                v[result] = v[last1];
                if last1 == 0 {
                    v[result - last2 - 1..result].copy_from_slice(&buffer[..=last2]);
                    return;
                }
                last1 -= 1;
            } else {
                v[result] = buffer[last2];
                if last2 == 0 {
                    return;
                }
                last2 -= 1;
            }
        }
    }
}

fn merge_sort_with_buffer(
    v: &mut [usize],
    buffer: &mut [usize],
    less: &impl Fn(usize, usize) -> bool,
) {
    const CHUNK: usize = 7;
    let len = v.len();
    for chunk in v.chunks_mut(CHUNK) {
        insertion_sort(chunk, less);
    }
    let buffer = &mut buffer[..len];
    let mut step = CHUNK;
    while step < len {
        merge_loop(v, buffer, step, less);
        step *= 2;
        merge_loop(buffer, v, step, less);
        step *= 2;
    }
}

fn insertion_sort(v: &mut [usize], less: &impl Fn(usize, usize) -> bool) {
    for i in 1..v.len() {
        let value = v[i];
        if less(value, v[0]) {
            v.copy_within(0..i, 1);
            v[0] = value;
        } else {
            let mut j = i;
            while less(value, v[j - 1]) {
                v[j] = v[j - 1];
                j -= 1;
            }
            v[j] = value;
        }
    }
}

/// Merges runs of `step` from `from` into `to`.
fn merge_loop(from: &[usize], to: &mut [usize], step: usize, less: &impl Fn(usize, usize) -> bool) {
    let mut at = 0;
    while from.len() - at >= 2 * step {
        merge(
            &from[at..at + step],
            &from[at + step..at + 2 * step],
            &mut to[at..],
            less,
        );
        at += 2 * step;
    }
    let mid = (from.len() - at).min(step);
    merge(&from[at..at + mid], &from[at + mid..], &mut to[at..], less);
}

fn merge(a: &[usize], b: &[usize], to: &mut [usize], less: &impl Fn(usize, usize) -> bool) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if less(b[j], a[i]) {
            to[i + j] = b[j];
            j += 1;
        } else {
            to[i + j] = a[i];
            i += 1;
        }
    }
    // One side is used up: the rest of the other follows.
    to[i + j..j + a.len()].copy_from_slice(&a[i..]);
    to[a.len() + j..a.len() + b.len()].copy_from_slice(&b[j..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_sort_is_a_stable_sort() {
        let mut x = 7u64;
        for len in 0..200 {
            let keys: Vec<u64> = (0..len)
                .map(|_| {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (x >> 33) % 13
                })
                .collect();
            let mut ours: Vec<usize> = (0..len).collect();
            stable_sort(&mut ours, |a, b| keys[a] < keys[b]);
            let mut std: Vec<usize> = (0..len).collect();
            std.sort_by_key(|&i| keys[i]);
            assert_eq!(ours, std, "{len}");
        }
    }

    #[test]
    fn stable_sort_takes_nan_keys() {
        let keys = [
            3.,
            f64::NAN,
            1.,
            2.,
            f64::NAN,
            0.,
            5.,
            4.,
            1.,
            f64::NAN,
            2.,
            0.,
            7.,
            6.,
            1.,
        ];
        let mut v: Vec<usize> = (0..keys.len()).collect();
        stable_sort(&mut v, |a, b| keys[a] < keys[b]);
        v.sort_unstable();
        assert_eq!(v, (0..keys.len()).collect::<Vec<_>>());
    }
}
