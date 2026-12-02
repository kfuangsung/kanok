//! Deterministic synthetic data for the linear-model tests.

use ndarray::{Array1, Array2};

/// Uniform [-1, 1) values from a 64-bit LCG.
pub(crate) fn uniform(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
}

/// `y = X·w + 3 + small noise`, with true weights `w_j = (j + 1)·(1 or −0.5)`.
pub(crate) fn regression_data(
    n: usize,
    d: usize,
    seed: u64,
) -> (Array2<f64>, Array1<f64>, Array1<f64>) {
    let mut next = uniform(seed);
    let x = Array2::from_shape_simple_fn((n, d), &mut next);
    let w = Array1::from_shape_fn(d, |j| (j as f64 + 1.) * if j % 2 == 0 { 1. } else { -0.5 });
    let noise = Array1::from_shape_simple_fn(n, || 0.01 * next());
    let y = x.dot(&w) + 3. + noise;
    (x, y, w)
}
