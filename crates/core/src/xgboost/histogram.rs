//! Sums of gradients per bin.

use std::ops::Range;

use rayon::prelude::*;

use super::bins::{Binned, Code, Codes, Group};
use super::objective::GradPair;

/// Sum of gradients and of second derivatives.
pub(crate) type Sum = [f64; 2];

/// Rows summed together; more are done in parallel. Fixed, so that the rounding (and with it the
/// trees) doesn't depend on the number of threads.
const ROWS: usize = 1 << 14;

/// Rows of a node: all of them, or those listed. `grads` has every row's gradients.
#[derive(Clone, Copy)]
pub(crate) struct NodeRows<'a> {
    pub rows: Option<&'a [u32]>,
    pub grads: &'a [GradPair],
}

impl<'a> NodeRows<'a> {
    fn len(&self) -> usize {
        self.rows.map_or(self.grads.len(), <[u32]>::len)
    }
}

/// The total of `grads`.
pub(super) fn total(grads: &[GradPair]) -> Sum {
    let parts: Vec<Sum> = grads
        .par_chunks(ROWS)
        .map(|c| {
            c.iter().fold([0.; 2], |s, g| {
                [s[0] + f64::from(g[0]), s[1] + f64::from(g[1])]
            })
        })
        .collect();
    parts
        .iter()
        .fold([0.; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
}

/// Fills `hist` (the group's slots) from the node's rows. `used` are the positions within the
/// group of the features to fill.
pub(crate) fn build(group: &Group, used: &[usize], node: NodeRows, hist: &mut [Sum]) {
    hist.fill([0.; 2]);
    let n = node.len();
    if n <= ROWS {
        return add(group, used, node, 0..n, hist);
    }
    let parts: Vec<Vec<Sum>> = (0..n.div_ceil(ROWS))
        .into_par_iter()
        .map(|b| {
            let mut part = vec![[0.; 2]; hist.len()];
            let block = b * ROWS..((b + 1) * ROWS).min(n);
            add(group, used, node, block, &mut part);
            part
        })
        .collect();
    for part in &parts {
        for (h, p) in hist.iter_mut().zip(part) {
            h[0] += p[0];
            h[1] += p[1];
        }
    }
}

/// Adds the rows `block` of the node.
fn add(group: &Group, used: &[usize], node: NodeRows, block: Range<usize>, hist: &mut [Sum]) {
    match &group.codes {
        Codes::Narrow(codes) => add_codes(codes, group, used, node, block, hist),
        Codes::Wide(codes) => add_codes(codes, group, used, node, block, hist),
    }
}

fn add_codes<C: Code>(
    codes: &[C],
    group: &Group,
    used: &[usize],
    node: NodeRows,
    block: Range<usize>,
    hist: &mut [Sum],
) {
    let width = group.offsets.len();
    // Checked once: `add` below relies on it. `Binned::new` makes codes that are below their
    // feature's number of slots, and `offsets` are where those begin, so `offset + code` is a slot
    // of the group.
    assert!(hist.len() == group.slots.len() && codes.len() == node.grads.len() * width);
    assert!(used.iter().all(|&k| k < width));
    let add = |row: usize, hist: &mut [Sum]| {
        assert!(row < node.grads.len());
        // SAFETY: `row` is in range, and so are its `width` codes and each code's slot (above).
        unsafe {
            let g = *node.grads.get_unchecked(row);
            let g = [f64::from(g[0]), f64::from(g[1])];
            let codes = codes.get_unchecked(row * width..(row + 1) * width);
            if used.len() == width {
                for (code, offset) in codes.iter().zip(&group.offsets) {
                    let h = hist.get_unchecked_mut(offset + code.index());
                    *h = [h[0] + g[0], h[1] + g[1]];
                }
            } else {
                for &k in used {
                    let slot = *group.offsets.get_unchecked(k) + codes.get_unchecked(k).index();
                    let h = hist.get_unchecked_mut(slot);
                    *h = [h[0] + g[0], h[1] + g[1]];
                }
            }
        }
    };
    match node.rows {
        None => block.for_each(|row| add(row, hist)),
        Some(rows) => rows[block].iter().for_each(|&row| add(row as usize, hist)),
    }
}

/// `hist -= other`.
pub(crate) fn subtract(hist: &mut [Sum], other: &[Sum]) {
    for (h, o) in hist.iter_mut().zip(other) {
        h[0] -= o[0];
        h[1] -= o[1];
    }
}

/// Cuts a histogram into one slice per group.
pub(super) fn by_group<'a>(hist: &'a mut [Sum], data: &Binned) -> Vec<&'a mut [Sum]> {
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

/// The slots of a feature within its group's.
pub(super) fn slots_in(group: &Group, data: &Binned, feature: usize) -> Range<usize> {
    let s = &data.slots[feature];
    s.start - group.slots.start..s.end - group.slots.start
}
