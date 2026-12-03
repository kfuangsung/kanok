mod common;

use common::gpu;
use kanok_gpu::{GpuError, gemm};
use ndarray::{Array2, array, s};

fn matrix(n: usize, d: usize, seed: u64) -> Array2<f32> {
    let mut state = seed.wrapping_mul(2).wrapping_add(1);
    Array2::from_shape_simple_fn((n, d), || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    })
}

fn check(a: &Array2<f32>, b: &Array2<f32>) {
    let want = a.mapv(f64::from).dot(&b.mapv(f64::from));
    let got = gemm(a.view(), b.view()).unwrap();
    assert_eq!(got.dim(), want.dim());
    // Error of a float32 sum of products: a few units in the last place times |a| |b|.
    let scale = a
        .mapv(|v| f64::from(v.abs()))
        .dot(&b.mapv(|v| f64::from(v.abs())));
    for ((g, w), s) in got.iter().zip(&want).zip(&scale) {
        assert!((f64::from(*g) - w).abs() <= 1e-5 * s + 1e-12, "{g} {w}");
    }
}

#[test]
fn matches_the_cpu_for_any_shape() {
    if !gpu() {
        return;
    }
    // Around the tile sizes (64, 128, 16), and not multiples of them.
    for (m, k, n) in [
        (64, 16, 128),
        (128, 32, 256),
        (1, 1, 1),
        (1, 384, 1000),
        (63, 15, 127),
        (65, 17, 129),
        (200, 100, 300),
        (300, 1, 5),
        (3, 777, 3),
    ] {
        check(&matrix(m, k, 1), &matrix(k, n, 2));
    }
}

#[test]
fn any_memory_layout_and_repeatable() {
    if !gpu() {
        return;
    }
    let (a, b) = (matrix(70, 40, 3), matrix(40, 90, 4));
    let first = gemm(a.view(), b.view()).unwrap();
    assert_eq!(gemm(a.view(), b.view()).unwrap(), first);
    let (at, bt) = (a.t().to_owned(), b.t().to_owned());
    assert_eq!(gemm(at.t(), bt.t()).unwrap(), first);
    let wide = matrix(140, 80, 5);
    let part = wide.slice(s![..;2, ..;2]);
    assert_eq!(
        gemm(part, b.view()).unwrap(),
        gemm(part.to_owned().view(), b.view()).unwrap()
    );
}

#[test]
fn empty_and_mismatched() {
    let bad = gemm(Array2::zeros((2, 3)).view(), Array2::zeros((4, 2)).view());
    assert!(matches!(bad, Err(GpuError::InvalidInput(_))));
    assert_eq!(
        gemm(Array2::zeros((0, 3)).view(), Array2::zeros((3, 2)).view())
            .unwrap()
            .dim(),
        (0, 2)
    );
    let no_inner = gemm(Array2::zeros((2, 0)).view(), Array2::zeros((0, 2)).view()).unwrap();
    assert_eq!(no_inner, array![[0., 0.], [0., 0.]]);
}

#[test]
fn too_large_is_an_error() {
    if !gpu() {
        return;
    }
    // 4 TB of output from 2 MB of input.
    let (a, b) = (Array2::zeros((1_000_000, 1)), Array2::zeros((1, 1_000_000)));
    let result = gemm(a.view(), b.view());
    assert!(matches!(result, Err(GpuError::Device(_))), "{result:?}");
    // The device still works afterwards.
    check(&matrix(10, 10, 6), &matrix(10, 10, 7));
}
