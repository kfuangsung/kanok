//! Exact k-nearest-neighbor search under Euclidean distance, shared by the
//! manifold-learning models.
//!
//! Squared distances come from matrix products (`|a|² + |b|² − 2 a·b`), which
//! is fast but loses digits to cancellation. They only *preselect*: every point
//! that could be among the `k` nearest given the rounding error is measured
//! again by subtracting coordinates, so the result is the one a plain loop
//! would give, ties broken by the lower index.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rayon::prelude::*;

/// Query rows handled by one rayon task.
const QUERY_TILE: usize = 64;
/// Data rows per matrix product.
const BLOCK_ROWS: usize = 1024;

/// The `k` nearest neighbors of each query, closest first.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Neighbors {
    pub k: usize,
    /// Row-major, `n_queries × k`.
    pub indices: Vec<u32>,
    /// Squared Euclidean distances, same layout.
    pub sq_dists: Vec<f64>,
}

impl Neighbors {
    pub fn row(&self, i: usize) -> (&[u32], &[f64]) {
        let r = i * self.k..(i + 1) * self.k;
        (&self.indices[r.clone()], &self.sq_dists[r])
    }
}

/// The `k` nearest other rows of each row of `x` (`k < n`).
pub(crate) fn knn(x: ArrayView2<f64>, k: usize) -> Neighbors {
    debug_assert!(k < x.nrows());
    search(x, x, k, true)
}

/// The `k` nearest rows of `data` for each row of `queries` (`k ≤ n`).
#[allow(dead_code)] // used by UMAP
pub(crate) fn knn_query(queries: ArrayView2<f64>, data: ArrayView2<f64>, k: usize) -> Neighbors {
    debug_assert!(k <= data.nrows());
    search(queries, data, k, false)
}

pub(crate) fn sq_dist(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    match (a.as_slice(), b.as_slice()) {
        (Some(a), Some(b)) => {
            let (ca, ra) = a.as_chunks::<8>();
            let (cb, rb) = b.as_chunks::<8>();
            let mut acc = [0f64; 8];
            for (x, y) in ca.iter().zip(cb) {
                for i in 0..8 {
                    let d = x[i] - y[i];
                    acc[i] += d * d;
                }
            }
            let tail: f64 = ra.iter().zip(rb).map(|(x, y)| (x - y) * (x - y)).sum();
            acc.iter().sum::<f64>() + tail
        }
        _ => a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum(),
    }
}

fn search(q: ArrayView2<f64>, x: ArrayView2<f64>, k: usize, skip_self: bool) -> Neighbors {
    let (nq, d) = q.dim();
    if k == 0 || nq == 0 {
        return Neighbors {
            k,
            indices: Vec::new(),
            sq_dists: Vec::new(),
        };
    }
    // Centering shrinks the norms, and with them the cancellation error.
    let mean = x.mean_axis(Axis(0)).expect("data has rows");
    let xc: Array2<f64> = &x - &mean;
    let qc: Array2<f64> = &q - &mean;
    let norms = |m: &Array2<f64>| -> Array1<f64> {
        m.rows()
            .into_iter()
            .map(|r| r.dot(&r))
            .collect::<Vec<_>>()
            .into()
    };
    let (xn, qn) = (norms(&xc), norms(&qc));
    let xn_max = xn.iter().copied().fold(0., f64::max);
    let unit = 8. * (d as f64 + 8.) * f64::EPSILON;

    let rows: Vec<Vec<(f64, u32)>> = (0..nq.div_ceil(QUERY_TILE))
        .into_par_iter()
        .flat_map_iter(|t| {
            let first = t * QUERY_TILE;
            let tile = qc.slice(s![first..(first + QUERY_TILE).min(nq), ..]);
            let mut cands: Vec<Candidates> = (0..tile.nrows())
                .map(|i| Candidates::new(k, unit * (qn[first + i] + xn_max)))
                .collect();
            for start in (0..xc.nrows()).step_by(BLOCK_ROWS) {
                let end = (start + BLOCK_ROWS).min(xc.nrows());
                let dots = tile.dot(&xc.slice(s![start..end, ..]).t());
                for (i, (c, row)) in cands.iter_mut().zip(dots.rows()).enumerate() {
                    for (j, (&dot, &xn)) in row.iter().zip(xn.slice(s![start..end])).enumerate() {
                        let id = start + j;
                        if !(skip_self && id == first + i) {
                            c.push(qn[first + i] + xn - 2. * dot, id as u32);
                        }
                    }
                }
            }
            cands
                .into_iter()
                .enumerate()
                .map(|(i, c)| {
                    let query = q.row(first + i);
                    let mut exact: Vec<(f64, u32)> = c
                        .finish()
                        .into_iter()
                        .map(|(_, id)| (sq_dist(query, x.row(id as usize)), id))
                        .collect();
                    exact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    exact.truncate(k);
                    exact
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut out = Neighbors {
        k,
        indices: Vec::with_capacity(nq * k),
        sq_dists: Vec::with_capacity(nq * k),
    };
    for (d, i) in rows.into_iter().flatten() {
        out.sq_dists.push(d);
        out.indices.push(i);
    }
    out
}

/// Every point whose approximate distance is within `slack` of the `k`-th best.
struct Candidates {
    k: usize,
    slack: f64,
    limit: f64,
    compact_at: usize,
    items: Vec<(f64, u32)>,
}

impl Candidates {
    fn new(k: usize, slack: f64) -> Self {
        Self {
            k,
            // Both the k-th best and the candidate may be off by the error bound.
            slack: 2. * slack,
            limit: f64::INFINITY,
            compact_at: 2 * k + 64,
            items: Vec::with_capacity(2 * k + 64),
        }
    }

    #[inline]
    fn push(&mut self, dist: f64, id: u32) {
        if dist <= self.limit {
            self.items.push((dist, id));
            if self.items.len() >= self.compact_at {
                self.compact();
            }
        }
    }

    fn compact(&mut self) {
        if self.items.len() > self.k {
            let (_, kth, _) = self
                .items
                .select_nth_unstable_by(self.k - 1, |a, b| a.0.total_cmp(&b.0));
            self.limit = kth.0 + self.slack;
            let limit = self.limit;
            self.items.retain(|c| c.0 <= limit);
        }
        // Many ties can survive; doubling keeps the total work linear.
        self.compact_at = (2 * self.items.len()).max(2 * self.k + 64);
    }

    fn finish(mut self) -> Vec<(f64, u32)> {
        self.compact();
        self.items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn naive(q: &Array2<f64>, x: &Array2<f64>, k: usize, skip_self: bool) -> Neighbors {
        let (mut indices, mut sq_dists) = (Vec::new(), Vec::new());
        for (i, qi) in q.rows().into_iter().enumerate() {
            let mut all: Vec<(f64, u32)> = x
                .rows()
                .into_iter()
                .enumerate()
                .filter(|(j, _)| !(skip_self && *j == i))
                .map(|(j, xj)| (sq_dist(qi, xj), j as u32))
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (d, j) in &all[..k] {
                indices.push(*j);
                sq_dists.push(*d);
            }
        }
        Neighbors {
            k,
            indices,
            sq_dists,
        }
    }

    fn normal(n: usize, d: usize, seed: u64) -> Array2<f64> {
        let mut rng = Rng::new(seed);
        Array2::from_shape_simple_fn((n, d), || rng.normal())
    }

    #[test]
    fn matches_a_plain_loop() {
        for (n, d, k) in [(5, 1, 4), (130, 3, 10), (1500, 17, 20)] {
            let x = normal(n, d, n as u64);
            assert_eq!(knn(x.view(), k), naive(&x, &x, k, true), "n={n}");
            let q = normal(70, d, 9);
            let k = k.min(n);
            assert_eq!(knn_query(q.view(), x.view(), k), naive(&q, &x, k, false));
        }
    }

    #[test]
    fn ties_go_to_the_lower_index_even_far_from_the_origin() {
        // A grid (many exact ties), shifted so that the norms dwarf the distances.
        let x = Array2::from_shape_fn((400, 2), |(i, j)| {
            1e6 + if j == 0 {
                (i % 20) as f64
            } else {
                (i / 20) as f64
            }
        });
        assert_eq!(knn(x.view(), 6), naive(&x, &x, 6, true));
        // One far-away point makes the norms large after centering too.
        let mut y = x.clone();
        y[[7, 0]] = -1e7;
        assert_eq!(knn(y.view(), 6), naive(&y, &y, 6, true));
    }

    #[test]
    fn duplicates() {
        let x = Array2::from_elem((300, 3), 2.5);
        let nn = knn(x.view(), 2);
        assert_eq!(nn.row(0), (&[1, 2][..], &[0., 0.][..]));
        assert_eq!(nn.row(1), (&[0, 2][..], &[0., 0.][..]));
        assert_eq!(nn.row(299).0, &[0, 1]);
    }
}
