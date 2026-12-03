//! Stochastic gradient descent on the map.
//!
//! Each edge pulls its two ends together, as often as its weight says; each pull
//! comes with a few pushes away from random points. Threads update the map
//! without locks ("Hogwild"): coordinates are relaxed atomics, so a race can lose
//! an update but is never undefined behavior. One thread visits the same edges
//! with the same random numbers in a fixed order.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use rayon::prelude::*;

use super::super::sparse::Sparse;
use crate::rng::Rng;

/// Edges per task; each task has its own random stream.
const CHUNK: usize = 4096;

pub(super) struct Layout<'a> {
    /// Row `i` of the graph pulls head `i` towards tails.
    pub graph: &'a Sparse,
    pub a: f64,
    pub b: f64,
    pub learning_rate: f64,
    pub negative_sample_rate: usize,
    pub n_epochs: usize,
    pub parallel: bool,
    pub seed: u64,
}

struct Edge {
    head: u32,
    tail: u32,
    /// Weight relative to the largest: the chance per epoch of being used.
    rate: f32,
}

/// A map other threads may be writing to.
struct Shared<'a>(&'a [AtomicU32]);

impl Shared<'_> {
    #[inline(always)]
    fn get(&self, i: usize) -> f32 {
        f32::from_bits(self.0[i].load(Relaxed))
    }

    #[inline(always)]
    fn add(&self, i: usize, v: f32) {
        self.0[i].store((self.get(i) + v).to_bits(), Relaxed);
    }
}

fn to_atomic(y: &[f32]) -> Vec<AtomicU32> {
    y.iter().map(|v| AtomicU32::new(v.to_bits())).collect()
}

impl Layout<'_> {
    /// Moves all points of the map (`n × dim`, row-major).
    pub fn fit(&self, y: &mut [f32], dim: usize) {
        let cells = to_atomic(y);
        self.run(&Shared(&cells), &Shared(&cells), true, dim);
        for (y, c) in y.iter_mut().zip(cells) {
            *y = f32::from_bits(c.into_inner());
        }
    }

    /// Moves `new` points against a `fixed` map.
    pub fn place(&self, new: &mut [f32], fixed: &[f32], dim: usize) {
        let (heads, tails) = (to_atomic(new), to_atomic(fixed));
        self.run(&Shared(&heads), &Shared(&tails), false, dim);
        for (y, c) in new.iter_mut().zip(heads) {
            *y = f32::from_bits(c.into_inner());
        }
    }

    fn run(&self, heads: &Shared, tails: &Shared, move_tails: bool, dim: usize) {
        let max = self.graph.values.iter().copied().fold(0., f64::max);
        let edges: Vec<Edge> = (0..self.graph.n_rows())
            .flat_map(|i| {
                self.graph.row(i).map(move |(j, w)| Edge {
                    head: i as u32,
                    tail: j as u32,
                    rate: (w / max) as f32,
                })
            })
            .collect();
        for n in 0..self.n_epochs {
            let alpha = self.learning_rate * (1. - n as f64 / self.n_epochs as f64);
            let chunk = |(c, edges): (usize, &[Edge])| {
                let mut rng = Rng::new(
                    self.seed ^ (((n as u64) << 32) | c as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                );
                let alpha = alpha as f32;
                match dim {
                    2 => self.step::<2>(edges, heads, tails, move_tails, dim, n, alpha, &mut rng),
                    3 => self.step::<3>(edges, heads, tails, move_tails, dim, n, alpha, &mut rng),
                    _ => self.step::<0>(edges, heads, tails, move_tails, dim, n, alpha, &mut rng),
                }
            };
            if self.parallel {
                edges.par_chunks(CHUNK).enumerate().for_each(chunk);
            } else {
                edges.chunks(CHUNK).enumerate().for_each(chunk);
            }
        }
    }

    /// One epoch over a chunk of edges. `D` is the dimension when it is known at
    /// compile time, else 0.
    #[allow(clippy::too_many_arguments)]
    fn step<const D: usize>(
        &self,
        edges: &[Edge],
        heads: &Shared,
        tails: &Shared,
        move_tails: bool,
        dim: usize,
        epoch: usize,
        alpha: f32,
        rng: &mut Rng,
    ) {
        let dim = if D == 0 { dim } else { D };
        let n_tails = tails.0.len() / dim;
        let (a, b) = (self.a as f32, self.b as f32);
        let now = epoch as f32;
        let sq_dist = |h: usize, t: usize| -> f32 {
            (0..dim)
                .map(|k| {
                    let d = heads.get(h + k) - tails.get(t + k);
                    d * d
                })
                .sum()
        };
        let clip = |v: f32| v.clamp(-4., 4.);
        for e in edges {
            // Used whenever the running total `epoch · rate` passes an integer
            // (so never in epoch 0, like umap-learn).
            if epoch == 0 || (now * e.rate).floor() <= ((now - 1.) * e.rate).floor() {
                continue;
            }
            let (h, t) = (e.head as usize * dim, e.tail as usize * dim);
            let d2 = sq_dist(h, t);
            if d2 > 0. {
                let power = d2.powf(b - 1.);
                let pull = -2. * a * b * power / (a * power * d2 + 1.);
                for k in 0..dim {
                    let g = clip(pull * (heads.get(h + k) - tails.get(t + k))) * alpha;
                    heads.add(h + k, g);
                    if move_tails {
                        tails.add(t + k, -g);
                    }
                }
            }
            for _ in 0..self.negative_sample_rate {
                let t = rng.below(n_tails) * dim;
                let d2 = sq_dist(h, t);
                if d2 > 0. {
                    let push = 2. * b / ((0.001 + d2) * (a * d2.powf(b) + 1.));
                    for k in 0..dim {
                        let g = clip(push * (heads.get(h + k) - tails.get(t + k)));
                        heads.add(h + k, g * alpha);
                    }
                }
            }
        }
    }
}
