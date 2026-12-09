//! Quantile bins of the features.

use std::ops::Range;

use ndarray::{ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;

/// Upper bounds of each feature's bins; a value `v` is in the first bin with `v < cut`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Cuts {
    pub values: Vec<f32>,
    /// `values[start[f]..start[f + 1]]` are the cuts of feature `f`.
    pub start: Vec<usize>,
}

impl Cuts {
    /// Cuts at the quantiles of the values that aren't NaN, weighted by `w`.
    pub fn new(x: ArrayView2<f32>, w: Option<ArrayView1<f64>>, max_bin: usize) -> Self {
        // Features read from the rows together: many when there are enough for every thread.
        let batch = (x.ncols() / (4 * rayon::current_num_threads())).clamp(1, 16);
        let per_feature: Vec<Vec<f32>> = (0..x.ncols().div_ceil(batch))
            .into_par_iter()
            .flat_map_iter(|c| {
                let features = c * batch..((c + 1) * batch).min(x.ncols());
                columns(x, w, features)
                    .into_iter()
                    .map(move |(values, w)| feature_cuts(values, w, max_bin))
            })
            .collect();
        let mut cuts = Self {
            values: Vec::new(),
            start: vec![0],
        };
        for c in per_feature {
            cuts.values.extend(c);
            cuts.start.push(cuts.values.len());
        }
        cuts
    }

    pub fn of(&self, f: usize) -> &[f32] {
        &self.values[self.start[f]..self.start[f + 1]]
    }

    /// The bin of a value of feature `f` that isn't NaN.
    pub fn bin(&self, f: usize, v: f32) -> usize {
        let cuts = self.of(f);
        cuts.partition_point(|c| *c <= v).min(cuts.len() - 1)
    }
}

/// A distinct value and the weight of the rows below it and up to it.
struct Distinct {
    value: f32,
    below: f64,
    upto: f64,
}

/// The values of some features that aren't NaN, and the weights of their rows if given.
fn columns(
    x: ArrayView2<f32>,
    w: Option<ArrayView1<f64>>,
    features: Range<usize>,
) -> Vec<(Vec<f32>, Vec<f64>)> {
    let mut out = vec![(Vec::with_capacity(x.nrows()), Vec::new()); features.len()];
    for (i, row) in x.rows().into_iter().enumerate() {
        let weight = w.map(|w| w[i]);
        if weight == Some(0.) {
            continue;
        }
        for (f, (values, weights)) in features.clone().zip(&mut out) {
            if !row[f].is_nan() {
                values.push(row[f]);
                weights.extend(weight);
            }
        }
    }
    out
}

fn feature_cuts(values: Vec<f32>, w: Vec<f64>, max_bin: usize) -> Vec<f32> {
    let distinct = if w.is_empty() {
        distinct(sorted(values).into_iter().map(|v| (v, 1.)))
    } else {
        let mut pairs: Vec<(f32, f64)> = values.into_iter().zip(w).collect();
        // Equal values are merged, so their order doesn't matter (up to rounding).
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        distinct(pairs.into_iter())
    };
    let Some(last) = distinct.last() else {
        return vec![1e-5];
    };
    let mut cuts = if distinct.len() <= max_bin {
        distinct[1..].iter().map(|e| e.value).collect()
    } else {
        quantiles(&distinct, max_bin)
    };
    cuts.push(last.value + (last.value.abs() + 1e-5));
    cuts
}

fn distinct(sorted: impl Iterator<Item = (f32, f64)>) -> Vec<Distinct> {
    let mut out: Vec<Distinct> = Vec::new();
    let mut total = 0.;
    for (value, w) in sorted {
        match out.last_mut() {
            Some(e) if e.value == value => e.upto += w,
            _ => out.push(Distinct {
                value,
                below: total,
                upto: total + w,
            }),
        }
        total += w;
    }
    out
}

/// Sorts numbers (no NaN) by the bytes of their bits, lowest first; small inputs by comparison.
fn sorted(mut values: Vec<f32>) -> Vec<f32> {
    const BITS: usize = 11;
    const BUCKETS: usize = 1 << BITS;
    if values.len() < 4 * BUCKETS {
        values.sort_unstable_by(f32::total_cmp);
        return values;
    }
    // Keys in the numbers' order: negative numbers flipped, positive ones above them.
    let key = |v: f32| {
        let bits = v.to_bits();
        bits ^ (((bits as i32 >> 31) as u32) | 0x8000_0000)
    };
    let mut from: Vec<u32> = values.iter().map(|v| key(*v)).collect();
    let mut to = vec![0u32; from.len()];
    for pass in 0..3 {
        let digit = |k: u32| (k >> (pass * BITS)) as usize % BUCKETS;
        let mut next = [0usize; BUCKETS];
        from.iter().for_each(|k| next[digit(*k)] += 1);
        let mut start = 0;
        for n in &mut next {
            (*n, start) = (start, start + *n);
        }
        for k in &from {
            let at = &mut next[digit(*k)];
            to[*at] = *k;
            *at += 1;
        }
        std::mem::swap(&mut from, &mut to);
    }
    for (v, k) in values.iter_mut().zip(&from) {
        let flip = !((*k as i32 >> 31) as u32) | 0x8000_0000;
        *v = f32::from_bits(k ^ flip);
    }
    values
}

/// The values nearest to the `i / max_bin` quantiles (`0 < i < max_bin`), each above the one
/// before it, as XGBoost picks them.
fn quantiles(distinct: &[Distinct], max_bin: usize) -> Vec<f32> {
    let n = distinct.len();
    let total = distinct[n - 1].upto;
    let mut cuts = Vec::with_capacity(max_bin);
    // Index of the last cut: the next one is above it.
    let (mut last, mut at) = (0, 0);
    for i in 1..max_bin {
        let rank = 2. * (i as f64 * total / max_bin as f64);
        while at < n - 2 && rank >= distinct[at + 1].below + distinct[at + 1].upto {
            at += 1;
        }
        let nearer = if rank < distinct[at].upto + distinct[at + 1].below {
            at
        } else {
            at + 1
        };
        last = nearer.max(last + 1);
        if last == n {
            break;
        }
        cuts.push(distinct[last].value);
    }
    cuts
}

/// Features whose codes are stored next to each other.
const GROUP: usize = 8;

/// The bins of the training rows. Features are in groups, and the codes of a group in row order,
/// so that one pass over a row's codes fills the histograms of all of the group's features.
pub(super) struct Binned {
    pub cuts: Cuts,
    /// Histogram slots of each feature: its bins, then one for missing values if it has any.
    pub slots: Vec<Range<usize>>,
    pub groups: Vec<Group>,
    /// The codes of each feature on its own, for moving rows to the children.
    pub columns: Vec<Codes>,
}

pub(crate) struct Group {
    pub features: Range<usize>,
    /// Histogram slots of the group, and where each feature's begin within them.
    pub slots: Range<usize>,
    pub offsets: Vec<usize>,
    pub codes: Codes,
}

/// `rows × features of the group`; a missing value's code is the feature's number of bins.
pub(crate) enum Codes {
    Narrow(Vec<u8>),
    Wide(Vec<u16>),
}

impl Codes {
    /// One vector per feature.
    pub(crate) fn columns(&self, width: usize) -> Vec<Self> {
        match self {
            Self::Narrow(codes) => transpose(codes, width).map(Self::Narrow).collect(),
            Self::Wide(codes) => transpose(codes, width).map(Self::Wide).collect(),
        }
    }
}

fn transpose<C: Code>(codes: &[C], width: usize) -> impl Iterator<Item = Vec<C>> {
    let n = codes.len() / width;
    let mut columns = vec![Vec::with_capacity(n); width];
    // Block by block, so that the reads of one block stay in the cache.
    for block in codes.chunks(width * 1024) {
        for (k, column) in columns.iter_mut().enumerate() {
            column.extend(block.iter().skip(k).step_by(width));
        }
    }
    columns.into_iter()
}

pub(crate) trait Code: Copy + Send + Sync {
    fn from_bin(bin: usize) -> Self;
    fn index(self) -> usize;
}

impl Code for u8 {
    fn from_bin(bin: usize) -> Self {
        bin as Self
    }
    fn index(self) -> usize {
        usize::from(self)
    }
}

impl Code for u16 {
    fn from_bin(bin: usize) -> Self {
        bin as Self
    }
    fn index(self) -> usize {
        usize::from(self)
    }
}

impl Binned {
    pub fn new(x: ArrayView2<f32>, w: Option<ArrayView1<f64>>, max_bin: usize) -> Self {
        let cuts = Cuts::new(x, w, max_bin);
        let has_missing: Vec<bool> = x
            .axis_iter(Axis(1))
            .into_par_iter()
            .map(|c| c.iter().any(|v| v.is_nan()))
            .collect();
        let mut slots = Vec::with_capacity(x.ncols());
        let mut end = 0;
        for (f, missing) in has_missing.iter().enumerate() {
            let start = end;
            end += cuts.of(f).len() + usize::from(*missing);
            slots.push(start..end);
        }
        let groups: Vec<Group> = (0..x.ncols())
            .step_by(GROUP)
            .map(|first| {
                let features = first..(first + GROUP).min(x.ncols());
                let group = &slots[features.clone()];
                let codes = if group.iter().all(|s| s.len() <= 256) {
                    Codes::Narrow(encode(x, &cuts, features.clone()))
                } else {
                    Codes::Wide(encode(x, &cuts, features.clone()))
                };
                let start = group[0].start;
                Group {
                    features,
                    slots: start..group[group.len() - 1].end,
                    offsets: group.iter().map(|s| s.start - start).collect(),
                    codes,
                }
            })
            .collect();
        let columns = groups
            .par_iter()
            .flat_map_iter(|g| g.codes.columns(g.features.len()))
            .collect();
        Self {
            cuts,
            slots,
            groups,
            columns,
        }
    }

    pub fn n_slots(&self) -> usize {
        self.slots.last().map_or(0, |s| s.end)
    }
}

fn encode<C: Code>(x: ArrayView2<f32>, cuts: &Cuts, features: Range<usize>) -> Vec<C> {
    const ROWS: usize = 1024;
    let width = features.len();
    let mut codes = vec![C::from_bin(0); x.nrows() * width];
    codes
        .par_chunks_mut(ROWS * width)
        .enumerate()
        .for_each(|(chunk, codes)| {
            for (i, codes) in codes.chunks_exact_mut(width).enumerate() {
                let row = x.row(chunk * ROWS + i);
                for (f, code) in features.clone().zip(codes) {
                    let v = row[f];
                    *code = C::from_bin(if v.is_nan() {
                        cuts.of(f).len()
                    } else {
                        cuts.bin(f, v)
                    });
                }
            }
        });
    codes
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn few_distinct_values_get_a_bin_each() {
        let x = array![[3f32], [1.], [2.], [2.], [1.]];
        let c = Cuts::new(x.view(), None, 256);
        // XGBoost's sentinel: the maximum plus its size plus 1e-5.
        assert_eq!(c.of(0), &[2., 3., 3. + (3. + 1e-5)]);
        let bins: Vec<_> = x.iter().map(|&v| c.bin(0, v)).collect();
        assert_eq!(bins, vec![2, 0, 1, 1, 0]);
        // Values outside the range seen in training go to the first and last bins.
        assert_eq!((c.bin(0, -9.), c.bin(0, 99.)), (0, 2));
    }

    #[test]
    fn missing_values_are_not_cut() {
        let x = array![[f32::NAN, f32::NAN], [1., f32::NAN], [4., f32::NAN]];
        let c = Cuts::new(x.view(), None, 256);
        assert_eq!(c.of(0), &[4., 4. + (4. + 1e-5)]);
        assert_eq!(c.of(1), &[1e-5]); // an all-missing feature still has one bin
    }

    #[test]
    fn many_values_are_cut_at_quantiles() {
        let x = Array2::from_shape_fn((1000, 1), |(i, _)| ((i * 37) % 1000) as f32);
        let c = Cuts::new(x.view(), None, 10);
        assert_eq!(c.of(0).len(), 10);
        let mut count = [0; 10];
        x.iter().for_each(|&v| count[c.bin(0, v)] += 1);
        assert!(count.iter().all(|n| (98..=102).contains(n)), "{count:?}");
        assert!(c.of(0).windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn radix_sort_orders_like_comparison() {
        let mut next = crate::linear_model::testdata::uniform(1);
        let mut values: Vec<f32> = (0..50_000)
            .map(|_| (next() * 10f64.powi((next() * 30.) as i32)) as f32)
            .collect();
        values.extend([0., -0., 1e-40, -1e-40, f32::MAX, f32::MIN]);
        let mut expected = values.clone();
        expected.sort_unstable_by(f32::total_cmp);
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(sorted(values)), bits(expected));
    }

    #[test]
    fn heavier_rows_get_narrower_bins() {
        let x = Array2::from_shape_fn((1000, 1), |(i, _)| i as f32);
        let w = ndarray::Array1::from_shape_fn(1000, |i| if i < 500 { 9. } else { 1. });
        let c = Cuts::new(x.view(), Some(w.view()), 10);
        let below = c.of(0).iter().filter(|v| **v < 500.).count();
        assert!((8..=9).contains(&below), "{:?}", c.of(0));
    }
}
