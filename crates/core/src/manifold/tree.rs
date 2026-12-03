//! Barnes–Hut tree: sums over all pairs of points in `O(n log n)`.
//!
//! The embedding is cut recursively into halves along each axis (a quadtree in
//! 2-D, an octree in 3-D). A cell that looks small from a point (its width over
//! its distance is below `angle`) acts as one heavy point at its center of mass.
//!
//! The tree is built from points sorted along a Morton (Z-order) curve: each
//! cell is then a contiguous range of points, and walking the sorted points
//! visits memory mostly in order. Nodes are stored in depth-first order with
//! the index of the next node to visit when a subtree is skipped, so the walk
//! needs no stack.

use rayon::prelude::*;

/// Cells with at most this many points are not split further.
const LEAF_SIZE: usize = 4;
/// Below this many points a parallel sort or loop isn't worth starting.
const PAR_MIN: usize = 2048;

#[derive(Debug, Clone, Copy)]
struct Node<const D: usize> {
    center_of_mass: [f64; D],
    count: f64,
    /// Squared width of the cell along its widest axis.
    sq_width: f64,
    /// Node to visit after skipping this one's subtree.
    skip: u32,
    start: u32,
    end: u32,
    leaf: bool,
}

/// A tree over points in `D` (1, 2 or 3) dimensions.
pub(super) struct Tree<const D: usize> {
    nodes: Vec<Node<D>>,
    /// Points in Morton order.
    points: Vec<[f64; D]>,
    /// `order[s]` is the original index of sorted point `s`.
    order: Vec<u32>,
}

/// What the points repel a given point with.
#[derive(Debug, Clone, Copy)]
pub(super) struct Repulsion<const D: usize> {
    /// `Σ_j w_ij b_ij (y_i − y_j)`.
    pub force: [f64; D],
    /// `Σ_j w_ij`, the point's share of the normalizer `Z`.
    pub weight: f64,
}

/// Student-t kernel with `dof` degrees of freedom: `b = 1 / (1 + d²/ν)`
/// and the unnormalized similarity `w = b^((ν + 1) / 2)`.
#[inline(always)]
pub(super) fn student_t(sq_dist: f64, dof: f64) -> (f64, f64) {
    let b = dof / (dof + sq_dist);
    let w = if dof == 1. {
        b
    } else if dof == 2. {
        b * b.sqrt()
    } else {
        b.powf((dof + 1.) / 2.)
    };
    (b, w)
}

impl<const D: usize> Tree<D> {
    pub fn new(y: &[[f64; D]]) -> Self {
        let bits = (62 / D).min(31) as u32;
        let (mut lo, mut hi) = ([f64::INFINITY; D], [f64::NEG_INFINITY; D]);
        for p in y {
            for a in 0..D {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let cells = (1u64 << bits) as f64;
        let scale: [f64; D] = std::array::from_fn(|a| {
            let range = hi[a] - lo[a];
            if range > 0. { cells / range } else { 0. }
        });
        let code = |p: &[f64; D]| -> u64 {
            let mut code = 0;
            for a in 0..D {
                let cell = (((p[a] - lo[a]) * scale[a]) as u64).min((1 << bits) - 1);
                code |= spread::<D>(cell) << a;
            }
            code
        };
        let keys: Vec<(u64, u32)> = if y.len() >= PAR_MIN {
            let mut keys: Vec<_> = y
                .par_iter()
                .enumerate()
                .map(|(i, p)| (code(p), i as u32))
                .collect();
            keys.par_sort_unstable();
            keys
        } else {
            let mut keys: Vec<_> = y
                .iter()
                .enumerate()
                .map(|(i, p)| (code(p), i as u32))
                .collect();
            keys.sort_unstable();
            keys
        };
        let widest = (0..D).map(|a| hi[a] - lo[a]).fold(0., f64::max);
        let mut tree = Self {
            nodes: Vec::with_capacity(y.len()),
            points: keys.iter().map(|&(_, i)| y[i as usize]).collect(),
            order: keys.iter().map(|&(_, i)| i).collect(),
        };
        if !y.is_empty() {
            tree.build(&keys, 0, y.len(), bits, widest);
        }
        tree
    }

    /// Adds the cell holding sorted points `start..end`, whose codes agree
    /// above the lowest `level` groups of `D` bits, and its subtree.
    /// `width` is the cell's width. Returns (count, coordinate sums).
    fn build(
        &mut self,
        keys: &[(u64, u32)],
        start: usize,
        end: usize,
        mut level: u32,
        mut width: f64,
    ) -> [f64; D] {
        let id = self.nodes.len();
        // Shrink to the smallest cell that still holds every point.
        let differing = keys[start].0 ^ keys[end - 1].0;
        while level > 0 && differing >> ((level - 1) * D as u32) == 0 {
            level -= 1;
            width /= 2.;
        }
        let leaf = level == 0 || end - start <= LEAF_SIZE;
        self.nodes.push(Node {
            center_of_mass: [0.; D],
            count: (end - start) as f64,
            sq_width: width * width,
            skip: 0,
            start: start as u32,
            end: end as u32,
            leaf,
        });
        let mut sum = [0.; D];
        if leaf {
            for p in &self.points[start..end] {
                for a in 0..D {
                    sum[a] += p[a];
                }
            }
        } else {
            let shift = (level - 1) * D as u32;
            let mut first = start;
            while first < end {
                let child = keys[first].0 >> shift;
                let last = first + keys[first..end].partition_point(|k| k.0 >> shift == child);
                let part = self.build(keys, first, last, level - 1, width / 2.);
                for a in 0..D {
                    sum[a] += part[a];
                }
                first = last;
            }
        }
        let skip = self.nodes.len() as u32;
        let node = &mut self.nodes[id];
        node.skip = skip;
        node.center_of_mass = sum.map(|s| s / node.count);
        sum
    }

    /// The repulsion on every point, in the original order.
    pub fn repulsion(&self, angle: f64, dof: f64) -> Vec<Repulsion<D>> {
        let n = self.points.len();
        let sorted: Vec<Repulsion<D>> = (0..n)
            .into_par_iter()
            .with_min_len(256)
            .map(|s| self.repulsion_at(s, angle * angle, dof))
            .collect();
        let mut out = sorted.clone();
        for (r, &i) in sorted.iter().zip(&self.order) {
            out[i as usize] = *r;
        }
        out
    }

    fn repulsion_at(&self, s: usize, sq_angle: f64, dof: f64) -> Repulsion<D> {
        let p = self.points[s];
        let mut out = Repulsion {
            force: [0.; D],
            weight: 0.,
        };
        let mut add = |q: &[f64; D], count: f64| {
            let diff: [f64; D] = std::array::from_fn(|a| p[a] - q[a]);
            let sq_dist: f64 = diff.iter().map(|d| d * d).sum();
            let (b, w) = student_t(sq_dist, dof);
            out.weight += count * w;
            let f = count * w * b;
            for (force, d) in out.force.iter_mut().zip(diff) {
                *force += f * d;
            }
        };
        let mut k = 0;
        while let Some(node) = self.nodes.get(k) {
            let (start, end) = (node.start as usize, node.end as usize);
            let inside = (start..end).contains(&s);
            if !inside {
                let sq_dist: f64 = (0..D)
                    .map(|a| (p[a] - node.center_of_mass[a]).powi(2))
                    .sum();
                if node.sq_width < sq_angle * sq_dist {
                    add(&node.center_of_mass, node.count);
                    k = node.skip as usize;
                    continue;
                }
            }
            // A cell holding the point itself is never summarized.
            if node.leaf {
                for (j, q) in self.points[start..end].iter().enumerate() {
                    if start + j != s {
                        add(q, 1.);
                    }
                }
                k = node.skip as usize;
            } else {
                k += 1;
            }
        }
        out
    }
}

/// Inserts `D − 1` zero bits before each bit of `x`.
fn spread<const D: usize>(mut x: u64) -> u64 {
    match D {
        1 => x,
        2 => {
            x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
            x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
            x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
            x = (x | (x << 2)) & 0x3333_3333_3333_3333;
            (x | (x << 1)) & 0x5555_5555_5555_5555
        }
        3 => {
            x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
            x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
            x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
            x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
            (x | (x << 2)) & 0x1249_2492_4924_9249
        }
        _ => unreachable!("trees have 1 to 3 dimensions"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn points<const D: usize>(n: usize, seed: u64) -> Vec<[f64; D]> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|_| std::array::from_fn(|_| rng.normal() * 5.))
            .collect()
    }

    fn exact<const D: usize>(y: &[[f64; D]], dof: f64) -> Vec<Repulsion<D>> {
        y.iter()
            .enumerate()
            .map(|(i, p)| {
                let mut r = Repulsion {
                    force: [0.; D],
                    weight: 0.,
                };
                for (j, q) in y.iter().enumerate() {
                    if i != j {
                        let d2: f64 = (0..D).map(|a| (p[a] - q[a]).powi(2)).sum();
                        let (b, w) = student_t(d2, dof);
                        r.weight += w;
                        for a in 0..D {
                            r.force[a] += w * b * (p[a] - q[a]);
                        }
                    }
                }
                r
            })
            .collect()
    }

    fn worst_error<const D: usize>(y: &[[f64; D]], angle: f64, dof: f64) -> f64 {
        let approx = Tree::new(y).repulsion(angle, dof);
        let truth = exact(y, dof);
        let scale = truth.iter().map(|r| r.weight).fold(0., f64::max);
        approx
            .iter()
            .zip(&truth)
            .flat_map(|(a, t)| {
                let df = (0..D).map(move |k| (a.force[k] - t.force[k]).abs());
                df.chain([(a.weight - t.weight).abs()])
            })
            .fold(0., f64::max)
            / scale
    }

    #[test]
    fn angle_zero_is_exact_and_error_grows_with_angle() {
        let (y1, y2, y3) = (
            points::<1>(300, 1),
            points::<2>(800, 2),
            points::<3>(800, 3),
        );
        assert!(worst_error(&y1, 0., 1.) < 1e-12);
        assert!(worst_error(&y2, 0., 1.) < 1e-12);
        assert!(worst_error(&y3, 0., 2.) < 1e-12);
        for (small, large) in [
            (worst_error(&y1, 0.2, 1.), worst_error(&y1, 0.8, 1.)),
            (worst_error(&y2, 0.2, 1.), worst_error(&y2, 0.8, 1.)),
            (worst_error(&y3, 0.2, 2.), worst_error(&y3, 0.8, 2.)),
        ] {
            assert!(small < large, "{small} {large}");
            assert!(small < 0.01 && large < 0.1, "{small} {large}");
        }
    }

    #[test]
    fn duplicates_and_flat_axes() {
        let same = vec![[1.5, -2.]; 100];
        let r = Tree::new(&same).repulsion(0.5, 1.);
        assert!(r.iter().all(|r| r.weight == 99. && r.force == [0., 0.]));
        // All points on a horizontal line, with repeats.
        let line: Vec<[f64; 2]> = (0..500).map(|i| [(i % 50) as f64, 3.]).collect();
        assert!(worst_error(&line, 0., 1.) < 1e-12);
        assert!(worst_error(&line, 0.5, 1.) < 0.05);
        assert!(Tree::<2>::new(&[]).repulsion(0.5, 1.).is_empty());
        let one = Tree::new(&[[1., 2.]]).repulsion(0.5, 1.);
        assert_eq!((one[0].weight, one[0].force), (0., [0., 0.]));
    }

    #[test]
    fn spread_interleaves() {
        let naive = |x: u64, d: usize| (0..62 / d).fold(0, |c, b| c | ((x >> b) & 1) << (b * d));
        for x in [0, 1, 5, 0x1234_5678, (1 << 31) - 1] {
            assert_eq!(spread::<2>(x), naive(x, 2));
        }
        for x in [0, 1, 5, 0x8_3456, (1 << 20) - 1] {
            assert_eq!(spread::<3>(x), naive(x, 3));
        }
    }
}
