//! Sums of gradients per bin.

use std::ops::Range;

use rayon::prelude::*;

use super::bins::{Binned, Code, Codes, Group};
use super::objective::GradPair;

/// Sum of gradients and of second derivatives.
pub(super) type Sum = [f64; 2];

/// Rows summed together; more are done in parallel. Fixed, so that the rounding (and with it the
/// trees) doesn't depend on the number of threads.
const ROWS: usize = 1 << 14;

/// The rows of a node, with their gradients in the same order.
#[derive(Clone, Copy)]
pub(super) struct NodeRows<'a> {
    pub rows: &'a [u32],
    pub grads: &'a [GradPair],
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
pub(super) fn build(group: &Group, used: &[usize], node: NodeRows, hist: &mut [Sum]) {
    hist.fill([0.; 2]);
    if node.rows.len() <= ROWS {
        return add(group, used, node, hist);
    }
    let parts: Vec<Vec<Sum>> = node
        .rows
        .par_chunks(ROWS)
        .zip(node.grads.par_chunks(ROWS))
        .map(|(rows, grads)| {
            let mut part = vec![[0.; 2]; hist.len()];
            add(group, used, NodeRows { rows, grads }, &mut part);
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

fn add(group: &Group, used: &[usize], node: NodeRows, hist: &mut [Sum]) {
    match &group.codes {
        Codes::Narrow(codes) => add_codes(codes, group, used, node, hist),
        Codes::Wide(codes) => add_codes(codes, group, used, node, hist),
    }
}

fn add_codes<C: Code>(
    codes: &[C],
    group: &Group,
    used: &[usize],
    node: NodeRows,
    hist: &mut [Sum],
) {
    let width = group.offsets.len();
    for (&row, g) in node.rows.iter().zip(node.grads) {
        let start = row as usize * width;
        let codes = &codes[start..start + width];
        let g = [f64::from(g[0]), f64::from(g[1])];
        if used.len() == width {
            for (code, offset) in codes.iter().zip(&group.offsets) {
                let h = &mut hist[offset + code.index()];
                h[0] += g[0];
                h[1] += g[1];
            }
        } else {
            for &k in used {
                let h = &mut hist[group.offsets[k] + codes[k].index()];
                h[0] += g[0];
                h[1] += g[1];
            }
        }
    }
}

/// `hist -= other`.
pub(super) fn subtract(hist: &mut [Sum], other: &[Sum]) {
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
