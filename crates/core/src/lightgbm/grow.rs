//! Grows one tree leaf by leaf, as LightGBM's `SerialTreeLearner` does: each step splits the
//! leaf whose best split gains the most.

use std::ops::Range;

use rayon::prelude::*;

use super::Missing;
use super::Params;
use super::bins::{Dataset, Mapper};
use super::split::{self, LeafSums, Split};
use crate::xgboost::bins::{Code, Codes};
use crate::xgboost::histogram::{self, NodeRows, Sum};
use crate::xgboost::objective::GradPair;

/// Rows summed or moved together.
const ROWS: usize = 1 << 14;

/// A split node, numbered and linked as in LightGBM: a child `c < 0` is leaf `!c`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Inner {
    pub feature: usize,
    /// The inner feature (see [`Dataset`]).
    pub inner: usize,
    pub threshold_bin: u32,
    pub threshold: f64,
    pub default_left: bool,
    pub missing: Missing,
    pub gain: f32,
    pub left: i32,
    pub right: i32,
    pub value: f64,
    pub weight: f64,
    pub count: u32,
    /// For a categorical feature, `left[bin]` says whether the bin goes left.
    pub left_bins: Vec<bool>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Leaf {
    pub value: f64,
    pub weight: f64,
    pub count: u32,
    pub parent: i32,
    pub depth: usize,
}

/// A grown tree, and which rows ended in each leaf.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Grown {
    pub inner: Vec<Inner>,
    pub leaves: Vec<Leaf>,
}

/// Buffers kept from tree to tree.
#[derive(Default)]
pub(super) struct Workspace {
    /// Rows of the tree, those of each leaf together.
    rows: Vec<u32>,
    moved: Vec<u32>,
    spare: Vec<Vec<Sum>>,
}

/// One leaf while the tree grows.
struct State {
    rows: Range<usize>,
    sums: LeafSums,
    best: Split,
    /// The histogram, once built.
    hist: Option<Vec<Sum>>,
    /// Features on which some split was good enough: the only ones its children look at.
    splittable: Vec<bool>,
}

/// Grows a tree on the rows `bag` (all of them if `None`), with one gradient pair per row of the
/// data and the inner features `used`. Returns the tree and the rows of each leaf, in order.
pub(super) fn grow<'w>(
    data: &Dataset,
    grads: &[GradPair],
    bag: Option<&[u32]>,
    used: &[bool],
    p: &Params,
    work: &'w mut Workspace,
) -> (Grown, Vec<&'w [u32]>) {
    work.rows.clear();
    match bag {
        Some(bag) => work.rows.extend_from_slice(bag),
        None => work
            .rows
            .par_extend((0..grads.len() as u32).into_par_iter().with_min_len(ROWS)),
    }
    let n = work.rows.len();
    work.moved.resize(n, 0);
    let sums = root_sums(grads, &work.rows);
    let mut tree = Grown {
        inner: Vec::new(),
        leaves: vec![Leaf {
            value: split::root_output(sums.g, sums.h, p),
            weight: sums.h,
            count: n as u32,
            parent: -1,
            depth: 0,
        }],
    };
    let mut leaves = vec![State {
        rows: 0..n,
        sums,
        best: Split::NONE,
        hist: None,
        splittable: used.to_vec(),
    }];
    let max_depth = p.max_depth.unwrap_or(usize::MAX);
    let search = Search { data, grads, p };
    let (mut left, mut right) = (0, None::<usize>);
    for _ in 0..p.num_leaves - 1 {
        search.children(&mut leaves, &tree, left, right, used, max_depth, work);
        let best = (1..leaves.len()).fold(0, |b, l| {
            if leaves[l].best.better_than(&leaves[b].best) {
                l
            } else {
                b
            }
        });
        if leaves[best].best.gain.is_nan() || leaves[best].best.gain <= 0. {
            break;
        }
        let new = split_leaf(data, &mut tree, &mut leaves, best, p, work);
        (left, right) = (best, Some(new));
    }
    for state in leaves.iter_mut() {
        if let Some(h) = state.hist.take() {
            work.spare.push(h);
        }
    }
    let rows = leaves.iter().map(|s| &work.rows[s.rows.clone()]).collect();
    (tree, rows)
}

/// The sums of the rows' gradients, in blocks of fixed size so that the rounding doesn't depend
/// on the number of threads.
fn root_sums(grads: &[GradPair], rows: &[u32]) -> LeafSums {
    let parts: Vec<[f64; 2]> = rows
        .par_chunks(ROWS)
        .map(|rows| {
            rows.iter().fold([0.; 2], |s, &r| {
                let g = grads[r as usize];
                [s[0] + f64::from(g[0]), s[1] + f64::from(g[1])]
            })
        })
        .collect();
    let [g, h] = parts
        .iter()
        .fold([0.; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
    LeafSums {
        g,
        h,
        n: rows.len() as u32,
    }
}

struct Search<'a> {
    data: &'a Dataset,
    grads: &'a [GradPair],
    p: &'a Params,
}

impl Search<'_> {
    /// Finds the best splits of a leaf just split (`left`, with `right` the new one; only `left`
    /// for the root), as LightGBM's `BeforeFindBestSplit` and `FindBestSplits` do.
    #[allow(clippy::too_many_arguments)]
    fn children(
        &self,
        leaves: &mut [State],
        tree: &Grown,
        left: usize,
        right: Option<usize>,
        used: &[bool],
        max_depth: usize,
        work: &mut Workspace,
    ) {
        let min_data = 2 * self.p.min_child_samples;
        let n_left = leaves[left].rows.len();
        let n_right = right.map_or(0, |r| leaves[r].rows.len());
        if tree.leaves[left].depth >= max_depth || (n_left < min_data && n_right < min_data) {
            leaves[left].best = Split::NONE;
            if let Some(r) = right {
                leaves[r].best = Split::NONE;
            }
            return;
        }
        let slots = self.data.n_slots();
        // The features to look at: those the parent could split on.
        let parent_ok = leaves[left].splittable.clone();
        let look: Vec<bool> = used.iter().zip(&parent_ok).map(|(u, s)| *u && *s).collect();
        let Some(right) = right else {
            let mut hist = take(&mut work.spare, slots);
            let state = &leaves[left];
            let rows = &work.rows[state.rows.clone()];
            let (best, ok) = self.leaf(rows, state.sums, &look, &mut hist, None);
            let state = &mut leaves[left];
            (state.best, state.splittable, state.hist) = (best, ok, Some(hist));
            return;
        };
        let (small, large) = if n_left < n_right {
            (left, right)
        } else {
            (right, left)
        };
        // The parent's histogram is under `left`; it becomes the larger child's.
        let parent = leaves[left]
            .hist
            .take()
            .expect("a split leaf has its histogram");
        let mut small_hist = take(&mut work.spare, slots);
        let state = &leaves[small];
        let rows = &work.rows[state.rows.clone()];
        let (best, ok) = self.leaf(rows, state.sums, &look, &mut small_hist, None);
        let state = &mut leaves[small];
        (state.best, state.splittable) = (best, ok);
        let mut large_hist = parent;
        let sums = leaves[large].sums;
        let (best, ok) = self.leaf(&[], sums, &look, &mut large_hist, Some(&small_hist));
        let state = &mut leaves[large];
        (state.best, state.splittable) = (best, ok);
        leaves[small].hist = Some(small_hist);
        leaves[large].hist = Some(large_hist);
    }

    /// Fills the histogram of the leaf with `rows` for the features in `look` (by subtracting
    /// `smaller` from the parent's, if given), and finds its best split.
    fn leaf(
        &self,
        rows: &[u32],
        sums: LeafSums,
        look: &[bool],
        hist: &mut [Sum],
        smaller: Option<&[Sum]>,
    ) -> (Split, Vec<bool>) {
        let data = self.data;
        let node = NodeRows {
            rows: Some(rows),
            grads: self.grads,
        };
        let mut parts = by_group(hist, data);
        let found: Vec<Vec<(Split, bool)>> = parts
            .par_iter_mut()
            .enumerate()
            .map(|(g, part)| {
                let group = &data.groups[g];
                let used: Vec<usize> = group.features.clone().filter(|&k| look[k]).collect();
                if used.is_empty() {
                    return Vec::new();
                }
                let start = group.slots.start;
                match smaller {
                    None => {
                        let positions: Vec<usize> =
                            used.iter().map(|k| k - group.features.start).collect();
                        histogram::build(group, &positions, node, part);
                        for &k in &used {
                            let s = &data.slots[k];
                            fix(
                                &mut part[s.start - start..s.end - start],
                                data.mapper(k),
                                sums,
                            );
                        }
                    }
                    Some(smaller) => {
                        for &k in &used {
                            let s = &data.slots[k];
                            let (from, to) = (s.start - start, s.end - start);
                            histogram::subtract(&mut part[from..to], &smaller[s.clone()]);
                        }
                    }
                }
                used.iter()
                    .map(|&k| {
                        let s = &data.slots[k];
                        let h = &part[s.start - start..s.end - start];
                        let mapper = data.mapper(k);
                        if mapper.is_categorical() {
                            split::categorical(k, h, mapper, sums, self.p)
                        } else {
                            split::numerical(k, h, mapper, sums, self.p)
                        }
                    })
                    .collect()
            })
            .collect();
        let mut best = Split::NONE;
        let mut ok = vec![false; data.n_inner()];
        let looked = (0..data.n_inner()).filter(|&k| look[k]);
        for (k, (split, splittable)) in looked.zip(found.into_iter().flatten()) {
            ok[k] = splittable;
            if split.better_than(&best) {
                best = split;
            }
        }
        (best, ok)
    }
}

/// LightGBM doesn't add up a feature's most frequent bin: it is the leaf's sums minus the other
/// bins' (`Dataset::FixHistogram`). Done the same way here, for the same rounding.
fn fix(hist: &mut [Sum], mapper: &Mapper, sums: LeafSums) {
    let most = mapper.most_freq_bin;
    if most == 0 {
        // The first bin: LightGBM's split search works it out from the leaf's sums itself.
        return;
    }
    let mut fixed = [sums.g, sums.h];
    for (_, h) in hist.iter().enumerate().filter(|(b, _)| *b != most) {
        fixed[0] -= h[0];
        fixed[1] -= h[1];
    }
    hist[most] = fixed;
}

fn take(pool: &mut Vec<Vec<Sum>>, slots: usize) -> Vec<Sum> {
    pool.pop().unwrap_or_else(|| vec![[0.; 2]; slots])
}

/// Cuts a histogram into one slice per group.
fn by_group<'a>(hist: &'a mut [Sum], data: &Dataset) -> Vec<&'a mut [Sum]> {
    let mut rest = hist;
    data.groups
        .iter()
        .map(|g| {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(g.slots.len());
            rest = tail;
            head
        })
        .collect()
}

/// Splits leaf `best` as its best split says: its left child keeps its number and the right one
/// gets the next. Returns the right one's.
fn split_leaf(
    data: &Dataset,
    tree: &mut Grown,
    leaves: &mut Vec<State>,
    best: usize,
    p: &Params,
    work: &mut Workspace,
) -> usize {
    let s = leaves[best].best.clone();
    let mapper = data.mapper(s.feature);
    let rows = leaves[best].rows.clone();
    let mut left_bins = Vec::new();
    if mapper.is_categorical() {
        left_bins = vec![false; mapper.num_bin];
        for &b in &s.cats {
            left_bins[b as usize] = true;
        }
    }
    let side = Side {
        codes: &data.columns[s.feature],
        threshold: s.threshold as usize,
        nan_bin: (mapper.missing == Missing::NaN && !mapper.is_categorical())
            .then_some(mapper.num_bin - 1),
        default_left: s.default_left,
        left_bins: &left_bins,
    };
    let n_left = partition(
        &side,
        &mut work.rows[rows.clone()],
        &mut work.moved[rows.clone()],
    );
    let middle = rows.start + n_left;
    let (right_count, left_count) = ((rows.end - middle) as u32, n_left as u32);

    let new_leaf = tree.leaves.len();
    let node = tree.inner.len() as i32;
    let parent = tree.leaves[best].parent;
    if parent >= 0 {
        let parent = &mut tree.inner[parent as usize];
        if parent.left == !(best as i32) {
            parent.left = node;
        } else {
            parent.right = node;
        }
    }
    let leaf = &tree.leaves[best];
    tree.inner.push(Inner {
        feature: data.real[s.feature],
        inner: s.feature,
        threshold_bin: s.threshold,
        threshold: mapper
            .bounds
            .get(s.threshold as usize)
            .copied()
            .unwrap_or(0.),
        default_left: s.default_left,
        missing: mapper.missing,
        gain: (s.gain + p.min_split_gain) as f32,
        left: !(best as i32),
        right: !(new_leaf as i32),
        value: leaf.value,
        weight: s.left.h + s.right.h,
        count: left_count + right_count,
        left_bins: left_bins.clone(),
    });
    let depth = leaf.depth + 1;
    let finite = |v: f64| if v.is_nan() { 0. } else { v };
    tree.leaves[best] = Leaf {
        value: finite(s.left_output),
        weight: s.left.h,
        count: left_count,
        parent: node,
        depth,
    };
    tree.leaves.push(Leaf {
        value: finite(s.right_output),
        weight: s.right.h,
        count: right_count,
        parent: node,
        depth,
    });

    let splittable = leaves[best].splittable.clone();
    let state = &mut leaves[best];
    state.rows = rows.start..middle;
    state.sums = LeafSums {
        n: left_count,
        ..s.left
    };
    state.best = Split::NONE;
    leaves.push(State {
        rows: middle..rows.end,
        sums: LeafSums {
            n: right_count,
            ..s.right
        },
        best: Split::NONE,
        hist: None,
        splittable,
    });
    new_leaf
}

/// Which side rows go to.
pub(super) struct Side<'a> {
    pub codes: &'a Codes,
    pub threshold: usize,
    /// The bin of missing values, if the feature has one.
    pub nan_bin: Option<usize>,
    pub default_left: bool,
    /// For a categorical feature, whether each bin goes left.
    pub left_bins: &'a [bool],
}

impl Side<'_> {
    fn each(&self, rows: &[u32], f: impl FnMut(usize, bool)) {
        match self.codes {
            Codes::Narrow(c) => self.each_code(c, rows, f),
            Codes::Wide(c) => self.each_code(c, rows, f),
        }
    }

    fn each_code<C: Code>(&self, codes: &[C], rows: &[u32], mut f: impl FnMut(usize, bool)) {
        let nan = self.nan_bin.unwrap_or(usize::MAX);
        if !self.left_bins.is_empty() {
            for (i, &row) in rows.iter().enumerate() {
                f(i, self.left_bins[codes[row as usize].index()]);
            }
            return;
        }
        for (i, &row) in rows.iter().enumerate() {
            let bin = codes[row as usize].index();
            let left = if bin == nan {
                self.default_left
            } else {
                bin <= self.threshold
            };
            f(i, left);
        }
    }
}

/// Puts the rows going left first, each side in its order. Returns how many go left.
fn partition(side: &Side, rows: &mut [u32], moved: &mut [u32]) -> usize {
    let sizes: Vec<(usize, usize)> = rows
        .par_chunks(ROWS)
        .zip(moved.par_chunks_mut(ROWS))
        .map(|(rows, to)| {
            let (mut left, n) = (0, rows.len());
            side.each(rows, |i, goes_left| {
                to[if goes_left { left } else { n - 1 - (i - left) }] = rows[i];
                left += usize::from(goes_left);
            });
            (left, n - left)
        })
        .collect();
    let n_left = sizes.iter().map(|s| s.0).sum();
    crate::xgboost::grow::gather(rows, moved, &sizes, n_left);
    n_left
}
