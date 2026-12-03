//! The fuzzy neighbor graph and the curve the map's distances follow.

use rayon::prelude::*;

use super::super::sparse::Sparse;

/// Entropy tolerance of the bandwidth search (umap-learn's `SMOOTH_K_TOLERANCE`).
const TOLERANCE: f64 = 1e-5;
/// Bandwidths are at least this fraction of the mean neighbor distance.
const MIN_SCALE: f64 = 1e-3;

/// Neighbor lists with distances, row-major, closest first.
pub(super) struct NeighborTable {
    pub k: usize,
    pub indices: Vec<u32>,
    pub dists: Vec<f64>,
}

impl NeighborTable {
    pub fn rows(&self) -> impl IndexedParallelIterator<Item = (&[u32], &[f64])> {
        self.indices
            .par_chunks(self.k)
            .zip(self.dists.par_chunks(self.k))
    }
}

/// Per row: the distance `rho` below which neighbors count fully, and the
/// bandwidth `sigma` at which `Σ exp(−(d − rho) / sigma)` over all neighbors but
/// the first is `log2(k)`.
///
/// `local_connectivity` is 1 when fitting (`rho` is the nearest nonzero distance)
/// and 0 when placing new rows (`rho` is 0).
pub(super) fn smooth_distances(nn: &NeighborTable, connect: bool) -> (Vec<f64>, Vec<f64>) {
    let target = (nn.k as f64).log2();
    let mean_all = nn.dists.iter().sum::<f64>() / nn.dists.len().max(1) as f64;
    nn.dists
        .par_chunks(nn.k)
        .map(|d| {
            let nearest = d.iter().copied().find(|d| *d > 0.).unwrap_or(0.);
            let rho = if connect { nearest } else { 0. };
            let (mut lo, mut hi, mut mid) = (0., f64::INFINITY, 1.);
            for _ in 0..64 {
                let sum: f64 = d[1..]
                    .iter()
                    .map(|d| {
                        if *d > rho {
                            (-(d - rho) / mid).exp()
                        } else {
                            1.
                        }
                    })
                    .sum();
                if (sum - target).abs() < TOLERANCE {
                    break;
                }
                if sum > target {
                    hi = mid;
                    mid = (lo + hi) / 2.;
                } else {
                    lo = mid;
                    mid = if hi == f64::INFINITY {
                        mid * 2.
                    } else {
                        (lo + hi) / 2.
                    };
                }
            }
            let mean = if rho > 0. {
                d.iter().sum::<f64>() / d.len() as f64
            } else {
                mean_all
            };
            (mid.max(MIN_SCALE * mean), rho)
        })
        .unzip()
}

/// How strongly a row at `dist` belongs to the neighborhood.
pub(super) fn membership(dist: f64, sigma: f64, rho: f64) -> f64 {
    if dist <= rho || sigma == 0. {
        1.
    } else {
        (-(dist - rho) / sigma).exp()
    }
}

/// The symmetric graph `a + b − a b` of the directed memberships.
/// `nn` lists each row itself among its neighbors; those entries are dropped.
pub(super) fn fuzzy_union(nn: &NeighborTable, sigmas: &[f64], rhos: &[f64]) -> Sparse {
    let n = sigmas.len();
    // (column, outgoing, incoming) per row.
    let mut rows: Vec<Vec<(u32, f64, f64)>> = vec![Vec::with_capacity(2 * nn.k); n];
    for i in 0..n {
        for e in i * nn.k..(i + 1) * nn.k {
            let j = nn.indices[e];
            if j as usize != i {
                let w = membership(nn.dists[e], sigmas[i], rhos[i]);
                rows[i].push((j, w, 0.));
                rows[j as usize].push((i as u32, 0., w));
            }
        }
    }
    let merged: Vec<Vec<(u32, f64)>> = rows
        .into_par_iter()
        .map(|mut row| {
            row.sort_unstable_by_key(|e| e.0);
            row.dedup_by(|next, kept| {
                let same = next.0 == kept.0;
                if same {
                    kept.1 += next.1;
                    kept.2 += next.2;
                }
                same
            });
            row.into_iter()
                .map(|(j, a, b)| (j, (a + b - a * b).min(1.)))
                .filter(|e| e.1 > 0.)
                .collect()
        })
        .collect();
    Sparse::from_rows(merged)
}

/// Drops entries below the largest divided by `n_epochs`: too weak to be sampled.
pub(super) fn drop_weak(graph: &Sparse, n_epochs: usize) -> Sparse {
    let max = graph.values.iter().copied().fold(0., f64::max);
    let limit = max / n_epochs as f64;
    Sparse::from_rows((0..graph.n_rows()).map(|i| {
        graph
            .row(i)
            .filter(|e| e.1 >= limit)
            .map(|(j, v)| (j as u32, v))
            .collect()
    }))
}

/// `a, b` such that `1 / (1 + a d^(2b))` best fits (least squares, 300 points on
/// `[0, 3 spread]`) an exponential decay that starts at `min_dist`.
pub(super) fn curve(spread: f64, min_dist: f64) -> (f64, f64) {
    let points: Vec<(f64, f64)> = (0..300)
        .map(|i| {
            let x = 3. * spread * f64::from(i) / 299.;
            let y = if x < min_dist {
                1.
            } else {
                (-(x - min_dist) / spread).exp()
            };
            (x, y)
        })
        .collect();
    let f = |x: f64, a: f64, b: f64| 1. / (1. + a * x.powf(2. * b));
    let cost =
        |a: f64, b: f64| -> f64 { points.iter().map(|&(x, y)| (f(x, a, b) - y).powi(2)).sum() };
    // Levenberg–Marquardt from (1, 1), where SciPy's curve_fit starts too.
    let (mut a, mut b, mut damping) = (1., 1., 1e-3);
    let mut current = cost(a, b);
    for _ in 0..500 {
        let (mut haa, mut hab, mut hbb, mut ga, mut gb) = (0., 0., 0., 0., 0.);
        for &(x, y) in points.iter().filter(|p| p.0 > 0.) {
            let power = x.powf(2. * b);
            let value = 1. / (1. + a * power);
            let da = -value * value * power;
            let db = -value * value * a * power * 2. * x.ln();
            let r = value - y;
            haa += da * da;
            hab += da * db;
            hbb += db * db;
            ga += da * r;
            gb += db * r;
        }
        let (maa, mbb) = (haa * (1. + damping), hbb * (1. + damping));
        let det = maa * mbb - hab * hab;
        let (sa, sb) = ((-ga * mbb + gb * hab) / det, (-gb * maa + ga * hab) / det);
        let next = cost(a + sa, b + sb);
        if a + sa > 0. && b + sb > 0. && next <= current {
            let small = sa.abs() <= 1e-12 * a && sb.abs() <= 1e-12 * b;
            (a, b, current) = (a + sa, b + sb, next);
            damping = (damping / 10.).max(1e-15);
            if small {
                break;
            }
        } else {
            damping *= 10.;
            if damping >= 1e15 {
                break;
            }
        }
    }
    (a, b)
}
