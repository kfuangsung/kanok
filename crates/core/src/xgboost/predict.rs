//! Predictions of fitted trees.
//!
//! The first levels of each tree are laid out as a complete binary tree, where the children of
//! node `i` are `2i + 1` and `2i + 2`. Leaves above the last of these levels are repeated below.
//!
//! With AVX2, the top of it is not walked at all: every test there is made for 16 rows at once, and clears
//! the places a row can't reach any more from a 32-bit mask, where bit `j` is the `j`-th node of
//! level 5. The lowest bit left is the row's (QuickScorer, Lucchese et al., 2015). The levels
//! below are walked, a fixed number of steps for every row, with no branch to mispredict. What is
//! left of trees deeper than that is followed node by node.

use ndarray::{ArrayView2, Axis};
use rayon::prelude::*;

use super::Node;

/// Rows that go through all the trees together, and rows per test of the top levels.
const ROWS: usize = 64;
const LANES: usize = 16;
/// Most levels laid out as a complete tree, and how many of them have masks.
const LEVELS: usize = 8;
const TOP: usize = 5;

struct Flat<'a> {
    levels: usize,
    /// Tests of the top levels, those that send missing values right first.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    masks: Vec<Mask>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    missing_right: usize,
    /// Nodes of the complete levels.
    tests: Vec<Test>,
    /// Where each path through them ends.
    ends: Vec<u32>,
    /// Prediction there, or NaN if the path goes on.
    values: Vec<f32>,
    nodes: &'a [Node],
}

#[derive(Clone, Copy)]
struct Test {
    feature: u32,
    /// 1 if a missing value goes left.
    default_left: u32,
    threshold: f32,
}

#[derive(Clone, Copy)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
struct Mask {
    feature: u32,
    threshold: f32,
    /// What a row that goes right can still reach.
    right: u32,
}

impl<'a> Flat<'a> {
    fn new(nodes: &'a [Node]) -> Self {
        let levels = depth(nodes, 0, LEVELS);
        let top = levels.min(TOP);
        // At a leaf, where a row goes next doesn't matter.
        let any = Test {
            feature: 0,
            default_left: 0,
            threshold: 0.,
        };
        let inner = (1 << levels) - 1;
        let mut tests = vec![any; inner];
        let mut masks = [Vec::new(), Vec::new()];
        let mut at = vec![0u32; 2 * inner + 1];
        for i in 0..inner {
            let node = &nodes[at[i] as usize];
            let (mut left, mut right) = (at[i], at[i]);
            if let Some(child) = node.left {
                tests[i] = Test {
                    feature: node.feature,
                    default_left: u32::from(node.default_left),
                    threshold: node.threshold,
                };
                (left, right) = (child, child + 1);
                let level = (i + 1).ilog2() as usize;
                if level < top {
                    // Places below the left child: `width` of them from `first`.
                    let width = 1 << (top - level - 1);
                    let first = (i + 1 - (1 << level)) * 2 * width;
                    masks[usize::from(node.default_left)].push(Mask {
                        feature: node.feature,
                        threshold: node.threshold,
                        right: !(((1u32 << width) - 1) << first),
                    });
                }
            }
            (at[2 * i + 1], at[2 * i + 2]) = (left, right);
        }
        let ends = at.split_off(inner);
        let value = |id: &u32| match &nodes[*id as usize] {
            node if node.left.is_none() => node.value,
            _ => f32::NAN,
        };
        let missing_right = masks[0].len();
        Self {
            levels,
            masks: masks.concat(),
            missing_right,
            tests,
            values: ends.iter().map(value).collect(),
            ends,
            nodes,
        }
    }

    /// The places rows `first..first + LANES` reach below the top levels.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1")]
    fn places(&self, block: &Block, first: usize) -> [u32; LANES] {
        use std::arch::x86_64::*;
        let values = |feature: u32| {
            let start = feature as usize * ROWS + first;
            let v: &[f32; LANES] = block.columns[start..start + LANES]
                .try_into()
                .expect("LANES values");
            v.as_ptr()
        };
        let mut low = _mm256_set1_epi32(-1);
        let mut high = low;
        let (missing_right, missing_left) = self.masks.split_at(self.missing_right);
        for m in missing_right {
            let (v, t) = (values(m.feature), _mm256_set1_ps(m.threshold));
            let right = _mm256_set1_epi32(m.right as i32);
            // SAFETY: `v` points to 16 values.
            let (a, b) = unsafe { (_mm256_loadu_ps(v), _mm256_loadu_ps(v.add(8))) };
            let a = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(a, t));
            let b = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LT_OQ>(b, t));
            low = _mm256_and_si256(low, _mm256_or_si256(a, right));
            high = _mm256_and_si256(high, _mm256_or_si256(b, right));
        }
        for m in missing_left {
            let (v, t) = (values(m.feature), _mm256_set1_ps(m.threshold));
            let right = _mm256_set1_epi32(m.right as i32);
            // SAFETY: `v` points to 16 values.
            let (a, b) = unsafe { (_mm256_loadu_ps(v), _mm256_loadu_ps(v.add(8))) };
            // "Not at least": also true for NaN.
            let a = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_NGE_UQ>(a, t));
            let b = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_NGE_UQ>(b, t));
            low = _mm256_and_si256(low, _mm256_or_si256(a, right));
            high = _mm256_and_si256(high, _mm256_or_si256(b, right));
        }
        let mut left = [0u32; LANES];
        // SAFETY: `left` has room for 16 values.
        unsafe {
            _mm256_storeu_si256(left.as_mut_ptr().cast(), low);
            _mm256_storeu_si256(left.as_mut_ptr().add(8).cast(), high);
        }
        for l in &mut left {
            *l = l.trailing_zeros();
        }
        left
    }

    /// The prediction for a row that reaches node `i` of level `from`.
    #[inline(always)]
    fn value(&self, block: &Block, r: usize, from: usize, mut i: usize) -> f32 {
        for _ in from..self.levels {
            let test = self.tests[i];
            let v = block.columns[test.feature as usize * ROWS + r];
            let left = u32::from(v < test.threshold) | (u32::from(v.is_nan()) & test.default_left);
            i = 2 * i + 2 - left as usize;
        }
        let end = i - self.tests.len();
        let value = self.values[end];
        if value.is_nan() {
            follow(self.nodes, self.ends[end], |f| block.columns[f * ROWS + r])
        } else {
            value
        }
    }
}

/// A block of rows, feature by feature: `features × ROWS`.
struct Block {
    columns: Vec<f32>,
}

impl Block {
    fn fill(&mut self, x: ArrayView2<f32>) {
        // A cache line of each row at a time.
        const LINE: usize = 16;
        for (part, x) in self
            .columns
            .chunks_mut(LINE * ROWS)
            .zip(x.axis_chunks_iter(Axis(1), LINE))
        {
            for (r, row) in x.rows().into_iter().enumerate() {
                let to = part[r..].iter_mut().step_by(ROWS);
                match row.to_slice() {
                    Some(row) => to.zip(row).for_each(|(to, v)| *to = *v),
                    None => to.zip(row).for_each(|(to, v)| *to = *v),
                }
            }
        }
    }
}

/// Levels of splits below `id`, counting no more than `most`.
fn depth(nodes: &[Node], id: usize, most: usize) -> usize {
    match nodes[id].left {
        Some(left) if most > 0 => {
            let left = left as usize;
            1 + depth(nodes, left, most - 1).max(depth(nodes, left + 1, most - 1))
        }
        _ => 0,
    }
}

/// The prediction of the leaf that a row reaches from node `id`.
fn follow(nodes: &[Node], id: u32, value: impl Fn(usize) -> f32) -> f32 {
    let mut node = &nodes[id as usize];
    while let Some(left) = node.left {
        let v = value(node.feature as usize);
        let goes_left = if v.is_nan() {
            node.default_left
        } else {
            v < node.threshold
        };
        node = &nodes[left as usize + usize::from(!goes_left)];
    }
    node.value
}

/// Adds each tree's prediction to `out` (`rows × columns`); tree `t` belongs to column
/// `t % columns`.
pub(super) fn add(trees: &[Vec<Node>], x: ArrayView2<f32>, columns: usize, out: &mut [f32]) {
    // Laying the trees out doesn't pay for a few rows.
    if x.nrows() < LANES {
        for (row, out) in x.rows().into_iter().zip(out.chunks_exact_mut(columns)) {
            for (t, tree) in trees.iter().enumerate() {
                out[t % columns] += follow(tree, 0, |f| row[f]);
            }
        }
        return;
    }
    let flat: Vec<Flat> = trees.iter().map(|t| Flat::new(t)).collect();
    let new_block = || Block {
        columns: vec![0.; x.ncols() * ROWS],
    };
    out.par_chunks_mut(ROWS * columns)
        .zip(x.axis_chunks_iter(Axis(0), ROWS))
        .for_each_init(new_block, |block, (out, x)| {
            block.fill(x);
            add_block(&flat, block, columns, out);
        });
}

fn add_block(trees: &[Flat], block: &Block, columns: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi1") {
        // SAFETY: the CPU has these features.
        return unsafe { add_block_avx2(trees, block, columns, out) };
    }
    add_block_any(trees, block, columns, out);
}

fn add_block_any(trees: &[Flat], block: &Block, columns: usize, out: &mut [f32]) {
    for (t, tree) in trees.iter().enumerate() {
        for (r, out) in out.chunks_exact_mut(columns).enumerate() {
            out[t % columns] += tree.value(block, r, 0, 0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1")]
fn add_block_avx2(trees: &[Flat], block: &Block, columns: usize, out: &mut [f32]) {
    for (t, tree) in trees.iter().enumerate() {
        let top = tree.levels.min(TOP);
        let first = (1 << top) - 1;
        for (b, out) in out.chunks_mut(LANES * columns).enumerate() {
            let places = tree.places(block, b * LANES);
            for (r, out) in out.chunks_exact_mut(columns).enumerate() {
                let i = first + places[r] as usize;
                out[t % columns] += tree.value(block, b * LANES + r, top, i);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    /// The path for CPUs without AVX2 gives what the dispatched one does.
    #[test]
    fn portable_path_is_the_same() {
        let leaf = |value| Node {
            left: None,
            feature: 0,
            threshold: 0.,
            default_left: false,
            value,
            gain: 0.,
            cover: 0.,
        };
        let split = |left, feature, threshold, default_left| Node {
            left: Some(left),
            feature,
            threshold,
            default_left,
            ..leaf(0.)
        };
        let tree = vec![
            split(1, 0, 0.5, true),
            split(3, 1, 0.25, false),
            leaf(1.),
            leaf(2.),
            split(5, 2, 0.75, true),
            leaf(3.),
            leaf(4.),
        ];
        let x = Array2::from_shape_fn((ROWS, 3), |(i, j)| match (i * 7 + j * 5) % 9 {
            0 => f32::NAN,
            k => k as f32 / 8.,
        });
        let mut block = Block {
            columns: vec![0.; 3 * ROWS],
        };
        block.fill(x.view());
        let flat = [Flat::new(&tree)];
        let mut any = vec![0.; ROWS];
        add_block_any(&flat, &block, 1, &mut any);
        let mut dispatched = vec![0.; ROWS];
        add_block(&flat, &block, 1, &mut dispatched);
        let followed: Vec<f32> = x
            .rows()
            .into_iter()
            .map(|r| follow(&tree, 0, |f| r[f]))
            .collect();
        assert_eq!(any, followed);
        assert_eq!(dispatched, followed);
    }
}
