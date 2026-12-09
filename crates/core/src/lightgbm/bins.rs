//! LightGBM's bins: where each feature is cut, found on a sample of the rows as LightGBM finds them
//! (`BinMapper::FindBin`), and the bins of the training rows.

use std::ops::Range;

use ndarray::ArrayView2;
use rayon::prelude::*;

use super::Missing;
use super::random::Random;
use crate::xgboost::bins::{Code, Codes, Group};

/// LightGBM's `kZeroThreshold`: smaller magnitudes count as zero when the bins are found.
pub(super) const ZERO: f64 = 1e-35f32 as f64;
/// Most frequent bins below this share of the rows aren't treated as sparse.
const SPARSE: f64 = 0.7;

/// How one feature's values are put into bins.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Mapper {
    pub num_bin: usize,
    pub missing: Missing,
    /// Upper bound of each bin: a value goes to the first with `value <= bound`. The last bound
    /// is infinity, or NaN for a feature with missing values (their bin).
    pub bounds: Vec<f64>,
    /// A feature that no split could use.
    pub trivial: bool,
    /// The bin of zero, and the bin with the most rows (as LightGBM chooses it).
    pub default_bin: usize,
    pub most_freq_bin: usize,
    /// For a categorical feature, the category of each bin; bin 0 (category −1) holds missing
    /// values, negative values and categories too rare for a bin of their own. Empty otherwise.
    pub categories: Vec<i32>,
    /// The categorical bins by category, sorted.
    lookup: Vec<(i32, u32)>,
}

/// Settings that decide the bins.
#[derive(Debug, Clone, Copy)]
pub(super) struct BinParams {
    pub max_bin: usize,
    pub min_data_in_bin: usize,
    pub min_data_in_leaf: usize,
    pub sample: usize,
    pub seed: i32,
}

/// Whether `b` is at most one step above `a` (LightGBM's `CheckDoubleEqualOrdered`).
fn equal_ordered(a: f64, b: f64) -> bool {
    b <= a.next_up()
}

/// Upper bounds of at most `max_bin` bins of `distinct` values (increasing) with `counts`.
fn greedy(
    distinct: &[f64],
    counts: &[i32],
    mut max_bin: i32,
    total: i64,
    min_data_in_bin: i32,
) -> Vec<f64> {
    let n = distinct.len();
    let mut bounds = Vec::new();
    let push = |bounds: &mut Vec<f64>, v: f64| {
        if bounds.last().is_none_or(|&b| !equal_ordered(b, v)) {
            bounds.push(v);
        }
    };
    if n as i32 <= max_bin {
        let mut in_bin = 0;
        for i in 0..n - 1 {
            in_bin += counts[i];
            if in_bin >= min_data_in_bin {
                let v = ((distinct[i] + distinct[i + 1]) / 2.).next_up();
                if bounds.last().is_none_or(|&b| !equal_ordered(b, v)) {
                    bounds.push(v);
                    in_bin = 0;
                }
            }
        }
        bounds.push(f64::INFINITY);
        return bounds;
    }
    if min_data_in_bin > 0 {
        max_bin = max_bin
            .min((total / i64::from(min_data_in_bin)) as i32)
            .max(1);
    }
    let mut mean_bin_size = total as f64 / f64::from(max_bin);
    let mut rest_bins = max_bin;
    let mut rest_samples = total as i32;
    let big: Vec<bool> = counts
        .iter()
        .map(|&c| f64::from(c) >= mean_bin_size)
        .collect();
    for (&c, _) in counts.iter().zip(&big).filter(|(_, b)| **b) {
        rest_bins -= 1;
        rest_samples -= c;
    }
    mean_bin_size = f64::from(rest_samples) / f64::from(rest_bins);
    // One more than LightGBM's: with `max_bin == 1` it writes one past the end, and reads it back.
    let size = max_bin as usize + 1;
    let (mut upper, mut lower) = (vec![f64::INFINITY; size], vec![f64::INFINITY; size]);
    let mut bins = 0;
    lower[0] = distinct[0];
    let mut in_bin = 0;
    for i in 0..n - 1 {
        if !big[i] {
            rest_samples -= counts[i];
        }
        in_bin += counts[i];
        let half = f64::max(1., mean_bin_size * 0.5);
        if big[i] || f64::from(in_bin) >= mean_bin_size || (big[i + 1] && f64::from(in_bin) >= half)
        {
            upper[bins] = distinct[i];
            bins += 1;
            lower[bins] = distinct[i + 1];
            if bins as i32 >= max_bin - 1 {
                break;
            }
            in_bin = 0;
            if !big[i] {
                rest_bins -= 1;
                mean_bin_size = f64::from(rest_samples) / f64::from(rest_bins);
            }
        }
    }
    bins += 1;
    for i in 0..bins - 1 {
        push(&mut bounds, ((upper[i] + lower[i + 1]) / 2.).next_up());
    }
    bounds.push(f64::INFINITY);
    bounds
}

/// Bounds with zero in a bin of its own (LightGBM's `FindBinWithZeroAsOneBin`).
fn zero_as_one_bin(
    distinct: &[f64],
    counts: &[i32],
    max_bin: i32,
    total: i64,
    min_data_in_bin: i32,
) -> Vec<f64> {
    let (mut left_data, mut zeros, mut right_data) = (0i64, 0i64, 0i64);
    for (&d, &c) in distinct.iter().zip(counts) {
        if d <= -ZERO {
            left_data += i64::from(c);
        } else if d > ZERO {
            right_data += i64::from(c);
        } else {
            zeros += i64::from(c);
        }
    }
    let n = distinct.len();
    let left = distinct.iter().position(|&d| d > -ZERO).unwrap_or(n);
    let mut bounds = Vec::new();
    if left > 0 && max_bin > 1 {
        let share = left_data as f64 / (total - zeros) as f64 * f64::from(max_bin - 1);
        let left_max_bin = (share as i32).max(1);
        bounds = greedy(
            &distinct[..left],
            &counts[..left],
            left_max_bin,
            left_data,
            min_data_in_bin,
        );
        if let Some(last) = bounds.last_mut() {
            *last = -ZERO;
        }
    }
    let right = (left..n).find(|&i| distinct[i] > ZERO);
    let right_max_bin = max_bin - 1 - bounds.len() as i32;
    match right {
        Some(start) if right_max_bin > 0 => {
            let more = greedy(
                &distinct[start..],
                &counts[start..],
                right_max_bin,
                right_data,
                min_data_in_bin,
            );
            bounds.push(ZERO);
            bounds.extend(more);
        }
        _ => bounds.push(f64::INFINITY),
    }
    bounds
}

impl Mapper {
    /// Finds the bins of a feature from the values of `total` sampled rows that aren't zero
    /// (`values`, NaN included); the others are zero.
    pub fn find(
        mut values: Vec<f64>,
        total: usize,
        p: &BinParams,
        filter: i64,
        categorical: bool,
    ) -> Self {
        let with_nan = values.len();
        values.retain(|v| !v.is_nan());
        let na = with_nan - values.len();
        let missing = if na == 0 { Missing::None } else { Missing::NaN };
        let zero_count = (total - values.len() - na) as i32;
        values.sort_unstable_by(f64::total_cmp);

        let (mut distinct, mut counts): (Vec<f64>, Vec<i32>) = (Vec::new(), Vec::new());
        if values.is_empty() || (values[0] > 0. && zero_count > 0) {
            distinct.push(0.);
            counts.push(zero_count);
        }
        if let Some(&first) = values.first() {
            distinct.push(first);
            counts.push(1);
        }
        for w in values.windows(2) {
            let (a, b) = (w[0], w[1]);
            if !equal_ordered(a, b) {
                if a < 0. && b > 0. {
                    distinct.push(0.);
                    counts.push(zero_count);
                }
                distinct.push(b);
                counts.push(1);
            } else {
                // The larger of two values a step apart.
                *distinct.last_mut().expect("pushed") = b;
                *counts.last_mut().expect("pushed") += 1;
            }
        }
        if values.last().is_some_and(|&v| v < 0.) && zero_count > 0 {
            distinct.push(0.);
            counts.push(zero_count);
        }

        if categorical {
            return Self::categorical(&distinct, &counts, na as i64, total, p, filter);
        }
        let (max_bin, min_data) = (p.max_bin as i32, p.min_data_in_bin as i32);
        let bounds = match missing {
            Missing::None => zero_as_one_bin(&distinct, &counts, max_bin, total as i64, min_data),
            Missing::NaN => {
                let total = (total - na) as i64;
                let mut b = zero_as_one_bin(&distinct, &counts, max_bin - 1, total, min_data);
                b.push(f64::NAN);
                b
            }
        };
        let num_bin = bounds.len();
        let mut in_bin = vec![0i64; num_bin];
        let mut bin = 0;
        for (&d, &c) in distinct.iter().zip(&counts) {
            while d > bounds[bin] && bin < num_bin - 1 {
                bin += 1;
            }
            in_bin[bin] += i64::from(c);
        }
        if missing == Missing::NaN {
            in_bin[num_bin - 1] = na as i64;
        }
        let mut mapper = Self {
            num_bin,
            missing,
            bounds,
            trivial: num_bin <= 1,
            default_bin: 0,
            most_freq_bin: 0,
            categories: Vec::new(),
            lookup: Vec::new(),
        };
        if !mapper.trivial && need_filter(&in_bin, total as i64, filter) {
            mapper.trivial = true;
        }
        mapper.most_frequent(&in_bin, total);
        mapper
    }

    /// The bins of a categorical feature: one per category, the most frequent first, until 99% of
    /// the rows are in them; missing and negative values, and the rest, share bin 0.
    fn categorical(
        distinct: &[f64],
        counts: &[i32],
        mut na: i64,
        total: usize,
        p: &BinParams,
        filter: i64,
    ) -> Self {
        let (mut cats, mut cat_counts): (Vec<i32>, Vec<i64>) = (Vec::new(), Vec::new());
        for (&d, &c) in distinct.iter().zip(counts) {
            let v = d as i32;
            if v < 0 {
                na += i64::from(c);
            } else if cats.last() != Some(&v) {
                cats.push(v);
                cat_counts.push(i64::from(c));
            } else {
                *cat_counts.last_mut().expect("pushed") += i64::from(c);
            }
        }
        let mut mapper = Self {
            num_bin: 1,
            missing: Missing::NaN,
            bounds: Vec::new(),
            trivial: true,
            default_bin: 0,
            most_freq_bin: 0,
            categories: vec![-1],
            lookup: Vec::new(),
        };
        let rest = total as i64 - na;
        if rest <= 0 {
            return mapper;
        }
        // By count, largest first; ties keep the order of the categories.
        let mut order: Vec<usize> = (0..cats.len()).collect();
        order.sort_by(|&a, &b| cat_counts[b].cmp(&cat_counts[a]));
        let cut = ((rest as f32 * 0.99f32) as f64 + 0.5) as i64;
        let distinct_count = cats.len() + usize::from(na > 0);
        let max_bin = distinct_count.min(p.max_bin);
        let mut in_bin = vec![0i64];
        let mut used = 0;
        for (i, &k) in order.iter().enumerate() {
            if !(used < cut || mapper.num_bin < max_bin) {
                break;
            }
            if cat_counts[k] < p.min_data_in_bin as i64 && i > 1 {
                break;
            }
            mapper.categories.push(cats[k]);
            in_bin.push(cat_counts[k]);
            used += cat_counts[k];
            mapper.num_bin += 1;
        }
        if mapper.num_bin - 1 == cats.len() && na == 0 {
            mapper.missing = Missing::None;
        }
        in_bin[0] = total as i64 - used;
        mapper.lookup = (mapper.categories.iter().copied().enumerate())
            .skip(1)
            .map(|(b, c)| (c, b as u32))
            .collect();
        mapper.lookup.sort_unstable();
        mapper.trivial = mapper.num_bin <= 1;
        if !mapper.trivial && in_bin.len() <= 2 {
            let total = total as i64;
            let ok = in_bin[..in_bin.len() - 1]
                .iter()
                .any(|&c| c >= filter && total - c >= filter);
            mapper.trivial = !ok;
        }
        mapper.most_frequent(&in_bin, total);
        mapper
    }

    pub fn is_categorical(&self) -> bool {
        !self.categories.is_empty()
    }

    /// Sets the bin of zero and the most frequent bin, as LightGBM chooses them.
    fn most_frequent(&mut self, in_bin: &[i64], total: usize) {
        let mapper = self;
        if !mapper.trivial {
            mapper.default_bin = mapper.bin(0.);
            let most = in_bin
                .iter()
                .enumerate()
                .fold(0, |best, (i, &c)| if c > in_bin[best] { i } else { best });
            let rate = in_bin[most] as f64 / total as f64;
            mapper.most_freq_bin = if most != mapper.default_bin && rate < SPARSE {
                mapper.default_bin
            } else {
                most
            };
        }
    }

    /// The bin of a value.
    pub fn bin(&self, mut v: f64) -> usize {
        if self.is_categorical() {
            if v.is_nan() || (v as i32) < 0 {
                return 0;
            }
            let v = v as i32;
            return self
                .lookup
                .binary_search_by_key(&v, |c| c.0)
                .map_or(0, |i| self.lookup[i].1 as usize);
        }
        if v.is_nan() {
            if self.missing == Missing::NaN {
                return self.num_bin - 1;
            }
            v = 0.;
        }
        let (mut l, mut r) = (
            0,
            self.num_bin - 1 - usize::from(self.missing == Missing::NaN),
        );
        while l < r {
            let m = (r + l - 1) / 2;
            if v <= self.bounds[m] {
                r = m;
            } else {
                l = m + 1;
            }
        }
        l
    }
}

/// Whether no split could leave `filter` sampled rows on both sides.
fn need_filter(in_bin: &[i64], total: i64, filter: i64) -> bool {
    let mut left = 0;
    for &c in &in_bin[..in_bin.len() - 1] {
        left += c;
        if left >= filter && total - left >= filter {
            return false;
        }
    }
    true
}

/// Features whose codes are stored next to each other.
const GROUP: usize = 8;

/// The training rows in bins. Features that no split could use are left out; the others are
/// "inner" features, numbered in order.
pub(super) struct Dataset {
    pub mappers: Vec<Mapper>,
    /// The feature of each inner feature.
    pub real: Vec<usize>,
    /// Histogram slots of each inner feature (one per bin).
    pub slots: Vec<Range<usize>>,
    pub groups: Vec<Group>,
    /// The codes of each inner feature on its own, for moving rows to the children.
    pub columns: Vec<Codes>,
}

impl Dataset {
    /// Bins `x`, whose features with `categorical` set hold categories.
    pub fn new(x: ArrayView2<f32>, p: &BinParams, categorical: &[bool]) -> Self {
        let n = x.nrows();
        let sample = Random::new(p.seed).sample(n, n.min(p.sample));
        let filter = ((p.min_data_in_leaf * sample.len()) as f64 / n as f64) as i64;
        let mappers: Vec<Mapper> = (0..x.ncols())
            .into_par_iter()
            .map(|f| {
                let column = x.column(f);
                let values = sample
                    .iter()
                    .map(|&i| f64::from(column[i]))
                    .filter(|v| v.abs() > ZERO || v.is_nan())
                    .collect();
                Mapper::find(values, sample.len(), p, filter, categorical[f])
            })
            .collect();
        let real: Vec<usize> = (0..mappers.len())
            .filter(|&f| !mappers[f].trivial)
            .collect();
        let mut slots = Vec::with_capacity(real.len());
        let mut end = 0;
        for &f in &real {
            slots.push(end..end + mappers[f].num_bin);
            end += mappers[f].num_bin;
        }
        let groups: Vec<Group> = (0..real.len())
            .step_by(GROUP)
            .map(|first| {
                let features = first..(first + GROUP).min(real.len());
                let narrow = features.clone().all(|k| slots[k].len() <= 256);
                let codes = if narrow {
                    Codes::Narrow(encode(x, &mappers, &real[features.clone()]))
                } else {
                    Codes::Wide(encode(x, &mappers, &real[features.clone()]))
                };
                let start = slots[first].start;
                Group {
                    slots: start..slots[features.end - 1].end,
                    offsets: features.clone().map(|k| slots[k].start - start).collect(),
                    features,
                    codes,
                }
            })
            .collect();
        let columns = groups
            .par_iter()
            .flat_map_iter(|g| g.codes.columns(g.features.len()))
            .collect();
        Self {
            mappers,
            real,
            slots,
            groups,
            columns,
        }
    }

    pub fn n_inner(&self) -> usize {
        self.real.len()
    }

    pub fn n_slots(&self) -> usize {
        self.slots.last().map_or(0, |s| s.end)
    }

    pub fn mapper(&self, inner: usize) -> &Mapper {
        &self.mappers[self.real[inner]]
    }

    /// The bin of row `row` for inner feature `inner`.
    pub fn code(&self, inner: usize, row: usize) -> usize {
        match &self.columns[inner] {
            Codes::Narrow(c) => c[row].index(),
            Codes::Wide(c) => c[row].index(),
        }
    }
}

/// `rows × features` codes, row by row.
fn encode<C: Code>(x: ArrayView2<f32>, mappers: &[Mapper], features: &[usize]) -> Vec<C> {
    const ROWS: usize = 1024;
    let width = features.len();
    let mut codes = vec![C::from_bin(0); x.nrows() * width];
    codes
        .par_chunks_mut(ROWS * width)
        .enumerate()
        .for_each(|(chunk, codes)| {
            for (i, codes) in codes.chunks_exact_mut(width).enumerate() {
                let row = x.row(chunk * ROWS + i);
                for (&f, code) in features.iter().zip(codes) {
                    *code = C::from_bin(mappers[f].bin(f64::from(row[f])));
                }
            }
        });
    codes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> BinParams {
        BinParams {
            max_bin: 255,
            min_data_in_bin: 3,
            min_data_in_leaf: 20,
            sample: 200_000,
            seed: 1,
        }
    }

    fn mapper(values: &[f64]) -> Mapper {
        let kept = values
            .iter()
            .copied()
            .filter(|v| v.abs() > ZERO || v.is_nan());
        // A split must leave 3 rows on each side.
        Mapper::find(kept.collect(), values.len(), &params(), 3, false)
    }

    #[test]
    fn few_values_are_cut_between_them() {
        let values: Vec<f64> = (0..100).map(|i| f64::from(i % 5 + 1)).collect();
        let m = mapper(&values);
        assert_eq!(m.missing, Missing::None);
        // Zero gets a bin of its own, below the values.
        assert_eq!(m.bounds[0], ZERO);
        assert_eq!(m.bounds[1], 1.5f64.next_up());
        assert_eq!(*m.bounds.last().unwrap(), f64::INFINITY);
        assert_eq!(m.bin(1.), 1);
        assert_eq!(m.bin(1.5), 1);
        assert_eq!(m.bin(1.6), 2);
        assert_eq!(m.bin(f64::NAN), m.bin(0.));
    }

    #[test]
    fn nan_has_the_last_bin() {
        let mut values: Vec<f64> = (0..100).map(|i| f64::from(i % 7) - 3.).collect();
        values[3] = f64::NAN;
        let m = mapper(&values);
        assert_eq!(m.missing, Missing::NaN);
        assert!(m.bounds.last().unwrap().is_nan());
        assert_eq!(m.bin(f64::NAN), m.num_bin - 1);
        assert!(m.bin(-3.) < m.bin(0.) && m.bin(0.) < m.bin(3.));
    }

    #[test]
    fn many_values_respect_max_bin() {
        let values: Vec<f64> = (0..10_000).map(|i| (f64::from(i) * 0.37).sin()).collect();
        let m = mapper(&values);
        assert!(m.num_bin <= 255);
        let bins: Vec<usize> = values.iter().map(|&v| m.bin(v)).collect();
        let mut sorted = values.clone();
        sorted.sort_by(f64::total_cmp);
        let ordered: Vec<usize> = sorted.iter().map(|&v| m.bin(v)).collect();
        assert!(ordered.windows(2).all(|w| w[0] <= w[1]));
        assert!(bins.iter().all(|&b| b < m.num_bin));
    }

    #[test]
    fn a_constant_is_trivial() {
        assert!(mapper(&[2.; 50]).trivial);
        assert!(mapper(&[0.; 50]).trivial);
    }
}
