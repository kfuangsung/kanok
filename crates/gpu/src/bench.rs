//! Time of the kernels alone, with inputs already on the GPU and outputs left there:
//!
//! ```text
//! cargo test --release -p kanok-gpu -- --ignored --nocapture compute_only
//! ```

use std::sync::Arc;
use std::time::Instant;

use ndarray::Array2;

use crate::device::upload;
use crate::gemm::multiply;
use crate::rows::{Rows, multiply_transposed};

fn matrix(n: usize, d: usize) -> Array2<f32> {
    Array2::from_shape_fn((n, d), |(i, j)| ((i * 31 + j * 17) % 101) as f32 / 101.)
}

/// The fastest of some runs, in seconds. Every run ends when the GPU is done.
fn best(mut f: impl FnMut()) -> f64 {
    f();
    (0..10)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "a benchmark"]
fn compute_only() {
    let report = |name: &str, seconds: f64, flops: f64| {
        let speed = flops / seconds / 1e9;
        println!("| {name} | {:.2} ms | {speed:.0} GFLOP/s |", seconds * 1e3);
    };
    for [m, k, n] in [[1024, 1024, 1024], [4096, 4096, 4096], [1024, 384, 98_304]] {
        let a = Arc::new(upload(matrix(m, k).view()).unwrap());
        let b = Arc::new(upload(matrix(k, n).view()).unwrap());
        let time = best(|| drop(multiply(&a, &b, [m, n]).unwrap()));
        let name = format!("({m} x {k}) · ({k} x {n})");
        report(&name, time, 2. * (m * k * n) as f64);
    }
    for [n, d, l] in [[20_000, 4096, 60], [100_000, 1024, 60]] {
        let x = Arc::new(upload(matrix(n, d).view()).unwrap());
        let y = Arc::new(upload(matrix(n, l).view()).unwrap());
        let time = best(|| drop(multiply_transposed(&x, &y, [n, d, l]).unwrap()));
        // Its result is summed on the CPU, so this one includes copying it back.
        let name = format!("({d} x {n}) · ({n} x {l}), result copied back");
        report(&name, time, 2. * (n * d * l) as f64);
    }
    let rows = Rows::upload(matrix(1_000_000, 64).mapv(f64::from).view()).unwrap();
    let centers = matrix(64, 128).mapv(f64::from);
    let time = best(|| drop(rows.multiply(centers.view()).unwrap()));
    report("(1000000 x 64) · (64 x 128)", time, 2. * 64e6 * 128.);
}
