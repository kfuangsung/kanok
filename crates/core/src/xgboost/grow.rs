//! Grows one tree, level by level.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use super::bins::{Binned, Code, Codes, Group};
use super::histogram::{self, NodeRows, Sum};
use super::objective::GradPair;
use super::split::{self, Split};
use super::{Node, Params};

/// Rows moved or given their leaf value together.
const ROWS: usize = 1 << 14;

/// Running margins of the training rows: `rows × columns` numbers as bits, so that threads can
/// update different rows of one slice.
pub(super) struct Margins {
    bits: Vec<AtomicU32>,
    columns: usize,
}

impl Margins {
    pub fn new(n: usize, base: &[f32]) -> Self {
        let bits = (0..n)
            .flat_map(|_| base.iter().map(|b| AtomicU32::new(b.to_bits())))
            .collect();
        Self {
            bits,
            columns: base.len(),
        }
    }

    pub fn copy_to(&self, out: &mut [f32]) {
        out.par_iter_mut()
            .zip(&self.bits)
            .with_min_len(ROWS)
            .for_each(|(o, b)| *o = f32::from_bits(b.load(Ordering::Relaxed)));
    }

    /// Each row belongs to one leaf, so no two threads update the same number.
    fn add(&self, row: u32, column: usize, value: f32) {
        let m = &self.bits[row as usize * self.columns + column];
        let sum = f32::from_bits(m.load(Ordering::Relaxed)) + value;
        m.store(sum.to_bits(), Ordering::Relaxed);
    }
}

/// A node that may still be split.
struct Open {
    id: usize,
    rows: Range<usize>,
    sum: Sum,
    gain: f32,
    hist: Vec<Sum>,
    split: Split,
}

/// Buffers kept from tree to tree.
#[derive(Default)]
pub(super) struct Workspace {
    rows: Vec<u32>,
    grads: Vec<GradPair>,
    moved_rows: Vec<u32>,
    moved_grads: Vec<GradPair>,
    spare: Vec<Vec<Sum>>,
}

/// Adds the fitted tree to `margins[.., column]`.
pub(super) struct Target<'a> {
    pub margins: &'a Margins,
    pub column: usize,
}

/// Grows a tree on `features` (increasing) with one gradient pair per row.
pub(super) fn grow(
    data: &Binned,
    features: &[usize],
    gradients: &[GradPair],
    p: &Params,
    target: &Target,
    work: &mut Workspace,
) -> Vec<Node> {
    let n = gradients.len();
    work.rows.clear();
    work.rows.par_extend((0..n as u32).into_par_iter());
    work.grads.clear();
    work.grads.extend_from_slice(gradients);
    work.moved_rows.resize(n, 0);
    work.moved_grads.resize(n, [0.; 2]);
    // Positions of the used features within each group.
    let used: Vec<Vec<usize>> = data
        .groups
        .iter()
        .map(|g| {
            let inside = features.iter().filter(|f| g.features.contains(f));
            inside.map(|f| f - g.features.start).collect()
        })
        .collect();
    let search = Search {
        data,
        used: &used,
        p,
    };

    let sum = histogram::total(gradients);
    let mut tree = vec![leaf(sum, p)];
    let mut root = Open {
        id: 0,
        rows: 0..n,
        sum,
        gain: split::gain(sum, p),
        hist: spare(&mut work.spare, data.n_slots()),
        split: Split::NONE,
    };
    search.root(&mut root, &work.rows, &work.grads);
    let mut level = vec![root];

    for depth in 1..=p.max_depth {
        let mut splitting = Vec::new();
        for node in level {
            if node.split.is_valid(p) {
                splitting.push(node);
            } else {
                let value = tree[node.id].value;
                let rows = &work.rows[node.rows];
                rows.par_chunks(ROWS).for_each(|rows| {
                    for &row in rows {
                        target.margins.add(row, target.column, value);
                    }
                });
                work.spare.push(node.hist);
            }
        }
        if splitting.is_empty() {
            return tree;
        }
        for node in &splitting {
            let s = &node.split;
            let left = tree.len();
            tree[node.id] = Node {
                left: Some(left as u32),
                feature: s.feature as u32,
                threshold: s.threshold,
                default_left: s.default_left,
                value: 0.,
                gain: s.gain,
                cover: node.sum[1] as f32,
            };
            tree.push(leaf(s.left, p));
            tree.push(leaf(s.right, p));
        }
        if depth == p.max_depth {
            splitting.par_iter().for_each(|node| {
                let left = tree[node.id].left.expect("just split") as usize;
                let values = [tree[left].value, tree[left + 1].value];
                let side = Side::new(data, &node.split);
                work.rows[node.rows.clone()]
                    .par_chunks(ROWS)
                    .for_each(|rows| {
                        side.each(rows, |i, goes_left| {
                            let value = values[usize::from(!goes_left)];
                            target.margins.add(rows[i], target.column, value);
                        });
                    });
            });
            work.spare.extend(splitting.into_iter().map(|n| n.hist));
            return tree;
        }

        let counts = partition(data, &splitting, work);
        // Histograms: build the smaller child's, and get the other by subtraction.
        let mut pairs: Vec<[Open; 2]> = splitting
            .into_iter()
            .zip(counts)
            .map(|(node, n_left)| {
                let id = tree[node.id].left.expect("just split") as usize;
                let middle = node.rows.start + n_left;
                let child = |id, rows: Range<usize>, sum, hist| Open {
                    id,
                    rows,
                    sum,
                    gain: split::gain(sum, p),
                    hist,
                    split: Split::NONE,
                };
                let fresh = spare(&mut work.spare, data.n_slots());
                let left_is_smaller = n_left <= node.rows.len() - n_left;
                let (a, b) = if left_is_smaller {
                    (fresh, node.hist)
                } else {
                    (node.hist, fresh)
                };
                [
                    child(id, node.rows.start..middle, node.split.left, a),
                    child(id + 1, middle..node.rows.end, node.split.right, b),
                ]
            })
            .collect();
        search.children(&mut pairs, &work.rows, &work.grads);
        level = pairs.into_iter().flatten().collect();
    }
    unreachable!("the loop returns at the last depth")
}

fn leaf(sum: Sum, p: &Params) -> Node {
    Node {
        left: None,
        feature: 0,
        threshold: 0.,
        default_left: false,
        value: split::weight(sum, p) * p.learning_rate,
        gain: 0.,
        cover: sum[1] as f32,
    }
}

fn spare(pool: &mut Vec<Vec<Sum>>, slots: usize) -> Vec<Sum> {
    pool.pop().unwrap_or_else(|| vec![[0.; 2]; slots])
}

struct Search<'a> {
    data: &'a Binned,
    used: &'a [Vec<usize>],
    p: &'a Params,
}

impl Search<'_> {
    fn root(&self, root: &mut Open, rows: &[u32], grads: &[GradPair]) {
        let node = NodeRows { rows, grads };
        let (sum, gain) = (root.sum, root.gain);
        let found: Vec<Split> = histogram::by_group(&mut root.hist, self.data)
            .into_par_iter()
            .enumerate()
            .map(|(g, hist)| {
                histogram::build(&self.data.groups[g], &self.used[g], node, hist);
                self.best(g, hist, (sum, gain))
            })
            .collect();
        found.iter().for_each(|s| root.split.keep_best(s));
    }

    fn children(&self, pairs: &mut [[Open; 2]], rows: &[u32], grads: &[GradPair]) {
        struct Task<'a> {
            group: usize,
            node: NodeRows<'a>,
            small: &'a mut [Sum],
            large: &'a mut [Sum],
            of_small: (Sum, f32),
            of_large: (Sum, f32),
        }
        let mut tasks = Vec::with_capacity(pairs.len() * self.data.groups.len());
        for [left, right] in pairs.iter_mut() {
            let (small, large) = if left.rows.len() <= right.rows.len() {
                (left, right)
            } else {
                (right, left)
            };
            let node = NodeRows {
                rows: &rows[small.rows.clone()],
                grads: &grads[small.rows.clone()],
            };
            let of_small = (small.sum, small.gain);
            let of_large = (large.sum, large.gain);
            let smalls = histogram::by_group(&mut small.hist, self.data);
            let larges = histogram::by_group(&mut large.hist, self.data);
            for (group, (small, large)) in smalls.into_iter().zip(larges).enumerate() {
                tasks.push(Task {
                    group,
                    node,
                    small,
                    large,
                    of_small,
                    of_large,
                });
            }
        }
        let found: Vec<[Split; 2]> = tasks
            .into_par_iter()
            .map(|t| {
                let group = &self.data.groups[t.group];
                histogram::build(group, &self.used[t.group], t.node, t.small);
                histogram::subtract(t.large, t.small);
                [
                    self.best(t.group, t.small, t.of_small),
                    self.best(t.group, t.large, t.of_large),
                ]
            })
            .collect();
        for ([left, right], found) in pairs.iter_mut().zip(found.chunks(self.data.groups.len())) {
            let left_is_small = left.rows.len() <= right.rows.len();
            for [small, large] in found {
                let (l, r) = if left_is_small {
                    (small, large)
                } else {
                    (large, small)
                };
                left.split.keep_best(l);
                right.split.keep_best(r);
            }
        }
    }

    /// The best split on the group's features; `hist` has the group's slots.
    fn best(&self, g: usize, hist: &[Sum], of_node: (Sum, f32)) -> Split {
        let group = &self.data.groups[g];
        let mut best = Split::NONE;
        for &k in &self.used[g] {
            let feature = group.features.start + k;
            let cuts = self.data.cuts.of(feature);
            let hist = &hist[histogram::slots_in(group, self.data, feature)];
            let missing = hist.get(cuts.len()).copied();
            let hist = (&hist[..cuts.len()], missing, cuts);
            split::search(feature, hist, of_node, self.p, &mut best);
        }
        best
    }
}

/// Tells which child rows go to.
struct Side<'a> {
    group: &'a Group,
    position: usize,
    left_bins: usize,
    /// Code of a missing value.
    missing: usize,
    default_left: bool,
}

impl<'a> Side<'a> {
    fn new(data: &'a Binned, s: &Split) -> Self {
        let group = data.group_of(s.feature);
        Self {
            group,
            position: s.feature - group.features.start,
            left_bins: s.left_bins,
            missing: data.cuts.of(s.feature).len(),
            default_left: s.default_left,
        }
    }

    /// Calls `f(i, goes_left)` for each of `rows`.
    fn each(&self, rows: &[u32], f: impl FnMut(usize, bool)) {
        match &self.group.codes {
            Codes::Narrow(codes) => self.each_code(codes, rows, f),
            Codes::Wide(codes) => self.each_code(codes, rows, f),
        }
    }

    fn each_code<C: Code>(&self, codes: &[C], rows: &[u32], mut f: impl FnMut(usize, bool)) {
        let width = self.group.offsets.len();
        for (i, &row) in rows.iter().enumerate() {
            let code = codes[row as usize * width + self.position].index();
            let by_bin = code < self.left_bins;
            let missing = code == self.missing;
            f(i, (by_bin && !missing) || (missing && self.default_left));
        }
    }
}

/// Reorders each node's rows so that those going left come first, keeping their order otherwise.
/// Returns how many go left, per node.
fn partition(data: &Binned, nodes: &[Open], work: &mut Workspace) -> Vec<usize> {
    struct Part<'a> {
        split: &'a Split,
        rows: &'a mut [u32],
        grads: &'a mut [GradPair],
        moved_rows: &'a mut [u32],
        moved_grads: &'a mut [GradPair],
    }
    // The nodes' rows are in increasing, disjoint ranges.
    let mut parts = Vec::with_capacity(nodes.len());
    let mut rest = (
        &mut work.rows[..],
        &mut work.grads[..],
        &mut work.moved_rows[..],
        &mut work.moved_grads[..],
    );
    let mut at = 0;
    for node in nodes {
        fn take<'a, T>(from: &mut &'a mut [T], skip: usize, n: usize) -> &'a mut [T] {
            let (_, tail) = std::mem::take(from).split_at_mut(skip);
            let (head, tail) = tail.split_at_mut(n);
            *from = tail;
            head
        }
        let (skip, n) = (node.rows.start - at, node.rows.len());
        at = node.rows.end;
        parts.push(Part {
            split: &node.split,
            rows: take(&mut rest.0, skip, n),
            grads: take(&mut rest.1, skip, n),
            moved_rows: take(&mut rest.2, skip, n),
            moved_grads: take(&mut rest.3, skip, n),
        });
    }
    parts
        .into_par_iter()
        .map(|part| {
            let side = Side::new(data, part.split);
            // Each block: those going left from its front, the others from its back, reversed.
            let counts: Vec<usize> = part
                .rows
                .par_chunks(ROWS)
                .zip(part.grads.par_chunks(ROWS))
                .zip(part.moved_rows.par_chunks_mut(ROWS))
                .zip(part.moved_grads.par_chunks_mut(ROWS))
                .map(|(((rows, grads), to_rows), to_grads)| {
                    let (mut left, n) = (0, rows.len());
                    side.each(rows, |i, goes_left| {
                        let to = if goes_left { left } else { n - 1 - (i - left) };
                        to_rows[to] = rows[i];
                        to_grads[to] = grads[i];
                        left += usize::from(goes_left);
                    });
                    left
                })
                .collect();
            let n_left = counts.iter().sum();
            let pieces = |counts: &[usize], n: usize| -> Vec<(usize, usize)> {
                let blocks = n.div_ceil(ROWS);
                (0..blocks)
                    .map(|b| (counts[b], ROWS.min(n - b * ROWS) - counts[b]))
                    .collect()
            };
            let sizes = pieces(&counts, part.rows.len());
            gather(part.rows, part.moved_rows, &sizes, n_left);
            gather(part.grads, part.moved_grads, &sizes, n_left);
            n_left
        })
        .collect()
}

/// Puts the blocks' left parts, then their right parts, together in `to`.
fn gather<T: Copy + Send + Sync>(
    to: &mut [T],
    from: &[T],
    sizes: &[(usize, usize)],
    n_left: usize,
) {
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
