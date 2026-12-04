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

#[derive(Clone, Copy)]
struct Penalties {
    lambda: f64,
    alpha: f64,
}

impl Penalties {
    fn of(p: &Params) -> Self {
        Self {
            lambda: f64::from(p.reg_lambda),
            alpha: f64::from(p.reg_alpha),
        }
    }
}

/// XGBoost's soft threshold: `g` moved towards zero by `alpha`.
#[inline(always)]
fn shrink(g: f64, alpha: f64) -> f64 {
    (g.abs() - alpha).max(0.).copysign(g)
}

/// The best value of a leaf with a positive sum of second derivatives.
#[inline(always)]
fn weight_of(g: f64, h: f64, p: Penalties) -> f32 {
    (-shrink(g, p.alpha) / (h + p.lambda)) as f32
}

/// How much that value lowers the loss (twice as much). Rounded like XGBoost's.
#[inline(always)]
fn gain_of(g: f64, h: f64, p: Penalties) -> f32 {
    let w = weight_of(g, h, p);
    -(2. * g * f64::from(w) + (h + p.lambda) * f64::from(w * w) + 2. * p.alpha * f64::from(w.abs()))
        as f32
}

pub(super) fn weight(s: Sum, p: &Params) -> f32 {
    if s[1] <= 0. {
        return 0.;
    }
    weight_of(s[0], s[1], Penalties::of(p))
}

pub(super) fn gain(s: Sum, p: &Params) -> f32 {
    if s[1] <= 0. {
        return 0.;
    }
    gain_of(s[0], s[1], Penalties::of(p))
}

/// Bins whose splits are evaluated together.
const BLOCK: usize = 64;

/// Sums on the side of the split that is being added up, and the gain of splitting there.
struct Block {
    g: [f64; BLOCK],
    h: [f64; BLOCK],
    gain: [f32; BLOCK],
}

impl Block {
    const ZERO: Self = Self {
        g: [0.; BLOCK],
        h: [0.; BLOCK],
        gain: [0.; BLOCK],
    };

    /// Fills `gain`, with -∞ for splits that aren't allowed; returns the largest.
    fn evaluate(&mut self, sum: Sum, node_gain: f32, p: &Params) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { self.evaluate_avx2(sum, node_gain, p) };
        }
        self.evaluate_any(sum, node_gain, p)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn evaluate_avx2(&mut self, sum: Sum, node_gain: f32, p: &Params) -> f32 {
        self.evaluate_any(sum, node_gain, p)
    }

    #[inline(always)]
    fn evaluate_any(&mut self, sum: Sum, node_gain: f32, p: &Params) -> f32 {
        let min = f64::from(p.min_child_weight);
        let p = Penalties::of(p);
        for ((g, h), gain) in self.g.iter().zip(&self.h).zip(&mut self.gain) {
            let (other_g, other_h) = (sum[0] - g, sum[1] - h);
            let allowed = (*h > 0.) & (other_h > 0.) & (*h >= min) & (other_h >= min);
            let value = gain_of(*g, *h, p) + gain_of(other_g, other_h, p) - node_gain;
            *gain = if allowed { value } else { f32::NEG_INFINITY };
        }
        // Eight maxima side by side: one running maximum can't be vectorized.
        let mut max = [f32::NEG_INFINITY; 8];
        for part in self.gain.as_chunks::<8>().0 {
            for (m, g) in max.iter_mut().zip(part) {
                *m = if *g > *m { *g } else { *m };
            }
        }
        max.into_iter().fold(f32::NEG_INFINITY, f32::max)
    }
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
    let bins = hist.len();
    let has_missing = missing.is_some_and(|m| m[1] != 0.);
    // Missing values on the right. With none, the last cut would leave nothing there.
    let forward = hist[..bins - usize::from(!has_missing)].iter();
    scan(forward, (sum, node_gain), p, best, |i, side, other| Split {
        left_bins: i + 1,
        left: side,
        right: other,
        ..Split::NONE
    });
    if has_missing {
        scan(
            hist.iter().rev(),
            (sum, node_gain),
            p,
            best,
            |i, side, other| Split {
                left_bins: bins - 1 - i,
                default_left: true,
                left: other,
                right: side,
                ..Split::NONE
            },
        );
    }
    // Marked by `scan`: the winner's feature and threshold are the same for both directions.
    if best.feature == usize::MAX {
        best.feature = feature;
        best.threshold = match best.left_bins {
            0 => f32::NEG_INFINITY,
            n => cuts[n - 1],
        };
    }
}

/// Adds up the bins in the order given and keeps the best split found, as `make` describes the
/// one after bin `i`, with `feature` left for [`search`] to fill in.
fn scan<'a>(
    mut bins: impl Iterator<Item = &'a Sum>,
    (sum, node_gain): (Sum, f32),
    p: &Params,
    best: &mut Split,
    make: impl Fn(usize, Sum, Sum) -> Split,
) {
    let mut block = Block::ZERO;
    let (mut side, mut start) = ([0.; 2], 0);
    loop {
        let mut n = 0;
        for (i, h) in bins.by_ref().take(BLOCK).enumerate() {
            side = [side[0] + h[0], side[1] + h[1]];
            (block.g[i], block.h[i]) = (side[0], side[1]);
            n = i + 1;
        }
        // A second derivative of zero isn't allowed, so these can't win.
        block.h[n..].fill(0.);
        let max = block.evaluate(sum, node_gain, p);
        if max > best.gain && max.is_finite() {
            let i = block.gain.iter().position(|g| *g == max).expect("there");
            let side = [block.g[i], block.h[i]];
            *best = Split {
                gain: max,
                feature: usize::MAX,
                ..make(start + i, side, [sum[0] - side[0], sum[1] - side[1]])
            };
        }
        if n < BLOCK {
            return;
        }
        start += BLOCK;
    }
}
