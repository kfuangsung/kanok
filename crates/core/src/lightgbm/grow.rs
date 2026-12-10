//! Grows one tree leaf by leaf, as LightGBM's `SerialTreeLearner` does: each step splits the
//! leaf whose best split gains the most.

use std::ops::Range;

use rayon::prelude::*;

use super::Missing;
use super::Params;
use super::bins::{Dataset, Mapper};
use super::split::{self, LeafSums, Split};
use crate::xgboost::bins::{Code, Codes};
use crate::xgboost::histogram::{self, Sum};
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
    /// The gradients of a leaf's rows, in order.
    ordered: Vec<GradPair>,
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

/// A grown tree and the rows of each leaf.
pub(super) type Result<'w> = (Grown, Vec<&'w [u32]>);

/// Grows a tree on the rows `bag` (all of them if `None`), with one gradient pair per row of the
/// data and the inner features `used`. Returns the tree and the rows of each leaf, in order.
pub(super) fn grow<'w>(
    data: &Dataset,
    grads: &[GradPair],
    bag: Option<&[u32]>,
    used: &[bool],
    p: &Params,
    work: &'w mut Workspace,
) -> Result<'w> {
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
            let ordered = &mut work.ordered;
            let (found, _) = self.search(rows, state.sums, &mut hist, None, &look, ordered);
            let state = &mut leaves[left];
            (state.best, state.splittable) = found;
            state.hist = Some(hist);
            return;
        };
        let (small, large) = if n_left < n_right {
            (left, right)
        } else {
            (right, left)
        };
        // The parent's histogram is under `left`; it becomes the larger child's.
        let mut large_hist = leaves[left]
            .hist
            .take()
            .expect("a split leaf has its histogram");
        let mut small_hist = take(&mut work.spare, slots);
        let rows = &work.rows[leaves[small].rows.clone()];
        let large_sums = leaves[large].sums;
        let (found, other) = self.search(
            rows,
            leaves[small].sums,
            &mut small_hist,
            Some((large_sums, &mut large_hist)),
            &look,
            &mut work.ordered,
        );
        (leaves[small].best, leaves[small].splittable) = found;
        (leaves[large].best, leaves[large].splittable) = other.expect("asked for");
        leaves[small].hist = Some(small_hist);
        leaves[large].hist = Some(large_hist);
    }
}

impl Search<'_> {
    /// Builds the histogram of the leaf with `rows`, and, given a larger sibling (its sums and its
    /// parent's histogram), turns the parent's into the sibling's by subtraction; then finds both
    /// best splits. Each feature is one task: it sums the leaf's rows in order, from their
    /// gradients gathered once, as LightGBM does on one thread.
    fn search(
        &self,
        rows: &[u32],
        sums: LeafSums,
        hist: &mut [Sum],
        larger: Option<(LeafSums, &mut [Sum])>,
        look: &[bool],
        buffer: &mut Vec<GradPair>,
    ) -> (Found, Option<Found>) {
        let data = self.data;
        let all = rows.len() == self.grads.len();
        let ordered: &[GradPair] = if all {
            self.grads
        } else {
            buffer.resize(rows.len(), [0.; 2]);
            let g = &mut buffer[..rows.len()];
            g.par_chunks_mut(ROWS)
                .zip(rows.par_chunks(ROWS))
                .for_each(|(g, rows)| {
                    for (g, &r) in g.iter_mut().zip(rows) {
                        *g = self.grads[r as usize];
                    }
                });
            g
        };
        let mut tasks: Vec<Task> = Vec::new();
        let large_sums = larger.as_ref().map(|l| l.0);
        let (mut rest, mut rest_large) = (hist, larger.map(|l| l.1));
        for (k, &look) in look.iter().enumerate() {
            let len = data.slots[k].len();
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(len);
            rest = tail;
            let head_large = rest_large.take().map(|r| {
                let (h, t) = r.split_at_mut(len);
                rest_large = Some(t);
                h
            });
            if look {
                tasks.push((k, head, head_large));
            }
        }
        let found: Vec<(usize, Best, Option<Best>)> = tasks
            .into_par_iter()
            .map(|(k, h, large)| {
                let mapper = data.mapper(k);
                h.fill([0.; 2]);
                match &data.columns[k] {
                    Codes::Narrow(c) => by_column(c, rows, all, ordered, h),
                    Codes::Wide(c) => by_column(c, rows, all, ordered, h),
                }
                fix(h, mapper, sums);
                let search = |h: &[Sum], sums| {
                    if mapper.is_categorical() {
                        split::categorical(k, h, mapper, sums, self.p)
                    } else {
                        split::numerical(k, h, mapper, sums, self.p)
                    }
                };
                let other = large.map(|l| {
                    histogram::subtract(l, h);
                    search(l, large_sums.expect("with a larger leaf"))
                });
                (k, search(h, sums), other)
            })
            .collect();
        let n = data.n_inner();
        let mut best = (Split::NONE, vec![false; n]);
        let mut best_large = large_sums.map(|_| (Split::NONE, vec![false; n]));
        for (k, (split, ok), other) in found {
            best.1[k] = ok;
            if split.better_than(&best.0) {
                best.0 = split;
            }
            if let (Some(b), Some((split, ok))) = (&mut best_large, other) {
                b.1[k] = ok;
                if split.better_than(&b.0) {
                    b.0 = split;
                }
            }
        }
        (best, best_large)
    }
}

/// A leaf's best split, and the features on which some split was good enough.
type Found = (Split, Vec<bool>);
/// One feature's best split, and whether any split was good enough.
type Best = (Split, bool);
/// A feature, its histogram in the leaf searched and, if any, in the larger sibling.
type Task<'a> = (usize, &'a mut [Sum], Option<&'a mut [Sum]>);

/// One feature's histogram over `rows`, whose gradients are `ordered` (or, with `all`, every row
/// in order).
fn by_column<C: Code>(codes: &[C], rows: &[u32], all: bool, ordered: &[GradPair], h: &mut [Sum]) {
    let mut add = |code: &C, g: &GradPair| {
        let s = &mut h[code.index()];
        *s = [s[0] + f64::from(g[0]), s[1] + f64::from(g[1])];
    };
    if all {
        codes.iter().zip(ordered).for_each(|(c, g)| add(c, g));
    } else {
        rows.iter()
            .zip(ordered)
            .for_each(|(&r, g)| add(&codes[r as usize], g));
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
    // Each block puts its left rows first and its right ones last, reversed; `gather` then puts
    // them in place, each side in its order.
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
    gather(rows, moved, &sizes, n_left);
    n_left
}

/// Copies each block's left values (first in `from`) and right ones (last, reversed) to `to`:
/// all left ones, then all right ones, each in order.
fn gather<T: Copy + Send + Sync>(
    to: &mut [T],
    from: &[T],
    sizes: &[(usize, usize)],
    n_left: usize,
) {
    if sizes.len() == 1 {
        let (left, n) = (sizes[0].0, from.len());
        to[..left].copy_from_slice(&from[..left]);
        for (to, from) in to[left..n].iter_mut().zip(from[left..n].iter().rev()) {
            *to = *from;
        }
        return;
    }
    let (mut lefts, mut rights) = to.split_at_mut(n_left);
    let mut jobs = Vec::with_capacity(sizes.len());
    for (block, &(l, r)) in from.chunks(ROWS).zip(sizes) {
        let (left, rest) = std::mem::take(&mut lefts).split_at_mut(l);
        lefts = rest;
        let (right, rest) = std::mem::take(&mut rights).split_at_mut(r);
        rights = rest;
        jobs.push((block, left, right));
    }
    jobs.into_par_iter().for_each(|(block, left, right)| {
        let (from_left, from_right) = block.split_at(left.len());
        left.copy_from_slice(from_left);
        for (to, from) in right.iter_mut().zip(from_right.iter().rev()) {
            *to = *from;
        }
    });
}
