mod common;

use common::gpu;
use kanok_gpu::{GpuError, Metric, knn};
use ndarray::{Array2, ArrayView1};

fn matrix(n: usize, d: usize) -> Array2<f64> {
    let mut state = 3u64;
    Array2::from_shape_simple_fn((n, d), || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.3
    })
}

fn distance(metric: Metric, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    match metric {
        Metric::Euclidean => (&a - &b).mapv(|v| v * v).sum(),
        Metric::Cosine => 1. - a.dot(&b) / (a.dot(&a) * b.dot(&b)).sqrt(),
    }
}

#[test]
fn matches_a_plain_loop() {
    if !gpu() {
        return;
    }
    for (n, d, k) in [(1, 1, 1), (40, 3, 40), (3_000, 12, 15), (2_100, 70, 5)] {
        for metric in [Metric::Euclidean, Metric::Cosine] {
            for shift in [0., 500.] {
                let x = matrix(n, d) + shift;
                let found = knn(x.view(), k, metric).unwrap();
                for (i, got) in found.rows().into_iter().enumerate() {
                    let to = |j: usize| distance(metric, x.row(i), x.row(j));
                    let mut all: Vec<f64> = (0..n).map(to).collect();
                    all.sort_by(f64::total_cmp);
                    let mut ids = got.to_vec();
                    ids.sort_unstable();
                    ids.dedup();
                    assert_eq!(ids.len(), k, "repeated");
                    for (j, want) in got.iter().zip(&all) {
                        let gap = (to(*j as usize) - want).abs();
                        assert!(
                            gap <= 1e-5 * want + 1e-12,
                            "n={n} {metric:?} row {i}: {gap}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn rejects_bad_input() {
    let invalid = |r: Result<_, GpuError>| assert!(matches!(r, Err(GpuError::InvalidInput(_))));
    invalid(knn(Array2::zeros((0, 2)).view(), 1, Metric::Euclidean));
    invalid(knn(Array2::zeros((3, 2)).view(), 4, Metric::Euclidean));
    invalid(knn(Array2::zeros((3, 2)).view(), 0, Metric::Euclidean));
    invalid(knn(
        Array2::from_elem((3, 2), f64::NAN).view(),
        1,
        Metric::Cosine,
    ));
}
