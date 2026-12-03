//! Spectral starting maps: eigenvectors of the graph's normalized Laplacian.

use faer::{Mat, Side};
use ndarray::{Array2, ArrayView2, Axis};
use rayon::prelude::*;

use super::super::sparse::Sparse;
use crate::decomposition::{NComponents, Pca, SvdSolver};
use crate::neighbors::sq_dist;
use crate::rng::Rng;

/// Relative residual at which an eigenvector is good enough to start from.
const TOLERANCE: f64 = 1e-4;
/// Lanczos vectors between restarts.
const BASIS: usize = 30;
/// Matrix–vector products after which the best vector so far is used.
const MAX_PRODUCTS: usize = 5000;

/// The connected component of each node, numbered by first appearance.
pub(super) fn components(graph: &Sparse) -> (usize, Vec<usize>) {
    let n = graph.n_rows();
    let mut label = vec![usize::MAX; n];
    let mut count = 0;
    let mut stack = Vec::new();
    for start in 0..n {
        if label[start] != usize::MAX {
            continue;
        }
        label[start] = count;
        stack.push(start);
        while let Some(i) = stack.pop() {
            for (j, _) in graph.row(i) {
                if label[j] == usize::MAX {
                    label[j] = count;
                    stack.push(j);
                }
            }
        }
        count += 1;
    }
    (count, label)
}

/// A starting map (`n × dim`). Components of a disconnected graph are laid out
/// separately, around positions that keep them apart.
pub(super) fn spectral_layout(
    x: ArrayView2<f64>,
    graph: &Sparse,
    dim: usize,
    rng: &mut Rng,
) -> Array2<f64> {
    let n = graph.n_rows();
    let (count, label) = components(graph);
    if count == 1 {
        return if n > dim + 1 {
            eigenvectors(graph, dim, rng)
        } else {
            uniform(n, dim, 10., rng)
        };
    }
    let centers = component_positions(x, count, &label, dim);
    let mut out = Array2::zeros((n, dim));
    for c in 0..count {
        let members: Vec<usize> = (0..n).filter(|&i| label[i] == c).collect();
        let gap = (0..count)
            .map(|o| sq_dist(centers.row(c), centers.row(o)).sqrt())
            .filter(|d| *d > 0.)
            .fold(f64::INFINITY, f64::min);
        let reach = if gap.is_finite() { gap / 2. } else { 1. };
        let part = if members.len() < 2 * dim || members.len() <= dim + 1 {
            uniform(members.len(), dim, reach, rng)
        } else {
            let mut y = eigenvectors(&subgraph(graph, &members), dim, rng);
            let largest = y.iter().fold(0f64, |m, v| m.max(v.abs()));
            if largest > 0. {
                y *= reach / largest;
            }
            y
        };
        for (row, &i) in part.rows().into_iter().zip(&members) {
            out.row_mut(i).assign(&(&row + &centers.row(c)));
        }
    }
    out
}

fn uniform(n: usize, dim: usize, reach: f64, rng: &mut Rng) -> Array2<f64> {
    Array2::from_shape_simple_fn((n, dim), || reach * (2. * rng.next_f64() - 1.))
}

/// Few components go on both ends of each axis. More are placed by a PCA of
/// their centroids (umap-learn embeds the centroids spectrally).
fn component_positions(
    x: ArrayView2<f64>,
    count: usize,
    label: &[usize],
    dim: usize,
) -> Array2<f64> {
    let mut out = Array2::zeros((count, dim));
    if count <= 2 * dim {
        let k = count.div_ceil(2);
        for c in 0..count {
            out[[c, c % k]] = if c < k { 1. } else { -1. };
        }
        return out;
    }
    let mut centroids = Array2::<f64>::zeros((count, x.ncols()));
    let mut sizes = vec![0.; count];
    for (row, &c) in x.rows().into_iter().zip(label) {
        centroids.row_mut(c).scaled_add(1., &row);
        sizes[c] += 1.;
    }
    for (mut row, size) in centroids.rows_mut().into_iter().zip(sizes) {
        row /= size;
    }
    let k = dim.min(x.ncols());
    let fitted = Pca::new(NComponents::Count(k))
        .svd_solver(SvdSolver::Full)
        .fit(centroids.view())
        .and_then(|pca| pca.transform(centroids.view()));
    if let Ok(z) = fitted {
        let largest = z.iter().fold(0f64, |m, v| m.max(v.abs()));
        if largest > 0. {
            for (mut o, z) in out.columns_mut().into_iter().zip(z.axis_iter(Axis(1))) {
                o.assign(&(&z / largest));
            }
        }
    }
    out
}

fn subgraph(graph: &Sparse, members: &[usize]) -> Sparse {
    let mut position = vec![u32::MAX; graph.n_rows()];
    for (p, &i) in members.iter().enumerate() {
        position[i] = p as u32;
    }
    Sparse::from_rows(
        members
            .iter()
            .map(|&i| graph.row(i).map(|(j, v)| (position[j], v)).collect()),
    )
}

/// The eigenvectors of the normalized Laplacian `I − D^(−1/2) W D^(−1/2)` of a
/// connected graph with the smallest eigenvalues after the trivial one, as columns.
///
/// Thick-restart Lanczos with full reorthogonalization, one eigenvector at a time.
/// Each solve leaves out the known top eigenvector `sqrt(degree)` and the vectors
/// already found, and starts from a random mix, so it also finds the further
/// directions of a repeated eigenvalue, which a single solve would miss.
pub(super) fn eigenvectors(graph: &Sparse, dim: usize, rng: &mut Rng) -> Array2<f64> {
    let n = graph.n_rows();
    let sqrt_degree: Vec<f64> = (0..n)
        .map(|i| graph.row(i).map(|e| e.1).sum::<f64>().sqrt())
        .collect();
    let normalized = Sparse {
        values: (0..n)
            .flat_map(|i| {
                let s = &sqrt_degree;
                graph.row(i).map(move |(j, v)| v / (s[i] * s[j]))
            })
            .collect(),
        ..graph.clone()
    };
    let multiply = |v: &[f64]| -> Vec<f64> {
        (0..n)
            .into_par_iter()
            .with_min_len(512)
            .map(|i| normalized.row(i).map(|(j, w)| w * v[j]).sum())
            .collect()
    };
    let mut locked = sqrt_degree;
    normalize(&mut locked);
    let mut locked = vec![locked];
    let mut guess: Option<Vec<f64>> = None;
    for _ in 0..dim {
        let (found, next) = top_eigenvector(&multiply, &locked, guess, n, rng);
        locked.push(found);
        guess = next;
    }
    Array2::from_shape_fn((n, dim), |(i, c)| locked[c + 1][i])
}

/// The top eigenvector of a symmetric operator orthogonal to `locked`, and an
/// approximation of the one after it.
fn top_eigenvector(
    multiply: &(impl Fn(&[f64]) -> Vec<f64> + Sync),
    locked: &[Vec<f64>],
    guess: Option<Vec<f64>>,
    n: usize,
    rng: &mut Rng,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let space = n - locked.len();
    let m = BASIS.min(space);
    let keep = (m / 3).max(1).min(m.saturating_sub(1));
    // Orthogonalizes `v` against the locked vectors and the basis, twice.
    let orthogonalize = |v: &mut [f64], basis: &[Vec<f64>]| {
        for _ in 0..2 {
            for vectors in [locked, basis] {
                let h: Vec<f64> = vectors.par_iter().map(|b| dot(v, b)).collect();
                subtract(v, vectors, &h);
            }
        }
    };
    let fresh = |basis: &[Vec<f64>], rng: &mut Rng| -> Vec<f64> {
        loop {
            let mut v: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
            orthogonalize(&mut v, basis);
            if normalize(&mut v) > 1e-8 {
                return v;
            }
        }
    };

    let mut start = fresh(&[], rng);
    if let Some(guess) = guess {
        axpy(&mut start, 1., &guess);
        orthogonalize(&mut start, &[]);
        normalize(&mut start);
    }
    let mut basis = vec![start];
    let mut products = 0;
    loop {
        let mut images: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut residual = None;
        for j in 0..m {
            let image = multiply(&basis[j]);
            products += 1;
            let mut v = image.clone();
            images.push(image);
            if j + 1 < basis.len() {
                continue; // kept from the last restart
            }
            orthogonalize(&mut v, &basis);
            // A tiny remainder means an invariant subspace: leave it in a new direction.
            let invariant = normalize(&mut v) < 1e-10;
            if basis.len() < m {
                basis.push(if invariant { fresh(&basis, rng) } else { v });
            } else if !invariant {
                residual = Some(v);
            }
        }
        // Rayleigh–Ritz on the basis: the eigenvalues of Vᵀ A V.
        let entries: Vec<f64> = (0..m * m)
            .into_par_iter()
            .map(|e| dot(&basis[e % m], &images[e / m]))
            .collect();
        let projected = Mat::from_fn(m, m, |i, j| (entries[j * m + i] + entries[i * m + j]) / 2.);
        let eigen = projected
            .self_adjoint_eigen(Side::Lower)
            .expect("finite symmetric matrix");
        // Ascending eigenvalues: the largest are the last columns.
        let combine = |of: &[Vec<f64>], c: usize| -> Vec<f64> {
            let mut v = vec![0.; n];
            for (i, b) in of.iter().enumerate() {
                axpy(&mut v, eigen.U()[(i, m - 1 - c)], b);
            }
            v
        };
        let top = combine(&basis, 0);
        let mut error = combine(&images, 0);
        axpy(&mut error, -eigen.S()[m - 1], &top);
        // The locked directions aren't part of the problem.
        orthogonalize(&mut error, &[]);
        let converged = dot(&error, &error).sqrt() < TOLERANCE;
        if converged || products >= MAX_PRODUCTS || m == space {
            return (top, (m > 1).then(|| combine(&basis, 1)));
        }
        let mut next: Vec<Vec<f64>> = (0..keep)
            .into_par_iter()
            .map(|c| combine(&basis, c))
            .collect();
        next.push(residual.unwrap_or_else(|| fresh(&next, rng)));
        basis = next;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let mut acc = [0.; 8];
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f64>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f64>()
}

fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// `v −= Σ h_k basis_k`, in parallel over blocks of `v`.
fn subtract(v: &mut [f64], basis: &[Vec<f64>], h: &[f64]) {
    const BLOCK: usize = 4096;
    v.par_chunks_mut(BLOCK).enumerate().for_each(|(c, v)| {
        for (b, h) in basis.iter().zip(h) {
            axpy(v, -h, &b[c * BLOCK..][..v.len()]);
        }
    });
}

fn normalize(v: &mut [f64]) -> f64 {
    let norm = dot(v, v).sqrt();
    if norm > 0. {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    norm
}
