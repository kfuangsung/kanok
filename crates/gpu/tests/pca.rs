mod common;

use common::gpu;
use kanok_core::decomposition::{NComponents, Pca, SvdSolver};
use kanok_gpu::{GpuError, pca};
use ndarray::Array2;

/// `n × d` data with a falling spectrum, mixed, away from the origin.
fn data(n: usize, d: usize) -> Array2<f64> {
    let mut state = 1u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let r = d.min(40);
    let scores = Array2::from_shape_fn((n, r), |(_, j)| next() * 0.85f64.powi(j as i32));
    let mix = Array2::from_shape_simple_fn((r, d), &mut next);
    scores.dot(&mix) + Array2::from_shape_simple_fn((n, d), || next() * 1e-3) + 5.
}

fn check(x: &Array2<f64>, k: usize) {
    let model = Pca::new(NComponents::Count(k));
    let exact = model
        .clone()
        .svd_solver(SvdSolver::Full)
        .fit(x.view())
        .unwrap();
    let got = pca(&model, x.view()).unwrap();
    for (a, b) in exact.singular_values.iter().zip(&got.singular_values) {
        assert!(
            (a - b).abs() < 1e-4 * exact.singular_values[0],
            "{a} {b} {:?}",
            x.dim()
        );
    }
    for (i, (a, b)) in exact
        .components
        .rows()
        .into_iter()
        .zip(got.components.rows())
        .enumerate()
    {
        let cos = a.dot(&b);
        assert!(cos > 0.9999, "component {i} of {:?}: {cos}", x.dim());
    }
    let (a, b) = (
        exact.explained_variance_ratio.sum(),
        got.explained_variance_ratio.sum(),
    );
    assert!((a - b).abs() < 1e-4);
    assert_eq!(got, pca(&model, x.view()).unwrap(), "not repeatable");
}

#[test]
fn matches_the_exact_solver() {
    if !gpu() {
        return;
    }
    for (n, d, k) in [
        (300, 20, 5),
        (1_025, 129, 8),
        (100, 2_000, 8),
        (20_000, 64, 6),
        (5_000, 700, 10),
    ] {
        check(&data(n, d), k);
    }
    // All components of a small matrix, and more rows than a chunk.
    check(&data(50, 3), 3);
    check(&data((1 << 18) + 5_000, 6), 2);
}

#[test]
fn degenerate_data() {
    if !gpu() {
        return;
    }
    let line = Array2::from_shape_fn((200, 10), |(i, _)| i as f64);
    let fit = pca(&Pca::new(NComponents::Count(3)), line.view()).unwrap();
    assert!((fit.explained_variance_ratio[0] - 1.).abs() < 1e-5);
    assert!(fit.components.iter().all(|v| v.is_finite()));
    pca(
        &Pca::new(NComponents::Count(1)),
        Array2::ones((20, 3)).view(),
    )
    .unwrap();
}

#[test]
fn rejects_bad_input() {
    let invalid =
        |r: Result<_, GpuError>| assert!(matches!(r, Err(GpuError::InvalidInput(_))), "{r:?}");
    invalid(pca(
        &Pca::new(NComponents::Count(9)),
        Array2::zeros((5, 4)).view(),
    ));
    invalid(pca(
        &Pca::new(NComponents::Count(1)),
        Array2::zeros((1, 4)).view(),
    ));
    invalid(pca(
        &Pca::new(NComponents::VarianceRatio(0.9)),
        Array2::zeros((5, 4)).view(),
    ));
    let mut large = Array2::zeros((5, 4));
    large[[0, 0]] = 1e30;
    invalid(pca(&Pca::new(NComponents::Count(1)), large.view()));
}
