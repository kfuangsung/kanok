mod common;

use common::gpu;
use kanok_core::cluster::{KMeans, KMeansInit, NInit};
use kanok_gpu::{GpuError, kmeans};
use ndarray::{Array1, Array2, Axis, s};

fn blobs(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut state = seed.wrapping_mul(2).wrapping_add(1);
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let centers = Array2::from_shape_simple_fn((7, d), || next() * 3.);
    Array2::from_shape_fn((n, d), |(i, j)| centers[[i % 7, j]] + next())
}

/// The CPU's fit, label by label, from the same starting centers.
fn check(x: &Array2<f64>, k: usize, w: Option<&Array1<f64>>) {
    let step = x.nrows() / k;
    let init = x.select(Axis(0), &(0..k).map(|i| i * step).collect::<Vec<_>>());
    let model = KMeans::new(k)
        .init(KMeansInit::Given(init))
        .tol(0.)
        .max_iter(30);
    let cpu = model.fit_weighted(x.view(), w.map(|w| w.view())).unwrap();
    let gpu = kmeans(&model, x.view(), w.map(|w| w.view())).unwrap();
    assert_eq!(cpu.labels, gpu.labels, "{:?} k={k}", x.dim());
    assert_eq!(cpu.n_iter, gpu.n_iter);
    let scale = x.iter().fold(0f64, |a, v| a.max(v.abs()));
    for (a, b) in cpu.centers.iter().zip(&gpu.centers) {
        assert!((a - b).abs() <= 1e-9 * scale, "{a} {b}");
    }
}

#[test]
fn same_labels_as_the_cpu() {
    if !gpu() {
        return;
    }
    for (n, d, k) in [
        (1, 1, 1),
        (64, 16, 2),
        (65, 17, 5),
        (3_000, 3, 127),
        (3_000, 40, 128),
        (3_000, 40, 129),
        (2_000, 8, 300),
        (500, 2, 500),
    ] {
        check(&blobs(n, d, 1), k, None);
    }
    let w = Array1::from_shape_fn(3_000, |i| (i % 4) as f64 * 0.3);
    check(&blobs(3_000, 20, 2), 11, Some(&w));
}

#[test]
fn ties_and_precision() {
    if !gpu() {
        return;
    }
    // Every row many times: centers repeat, and some clusters stay empty. Each a different
    // number of times, or rounding would choose among the rows farthest from a center.
    let few = blobs(10, 4, 3);
    let which: Vec<usize> = (0..10).flat_map(|v| vec![v; 100 + 17 * v]).collect();
    let repeated = Array2::from_shape_fn((1_700, 4), |(i, j)| few[[which[i * 7 % 1_765], j]]);
    check(&repeated, 25, None);
    // On a grid, distances to several centers are equal.
    let grid = Array2::from_shape_fn(
        (4_096, 2),
        |(i, j)| if j == 0 { i / 64 } else { i % 64 } as f64,
    );
    check(&grid, 16, None);
    // Detail far below single precision, and far from the origin.
    let offset = blobs(2_000, 6, 4) * 1e-3 + 1e6;
    check(&offset, 9, None);
    let mut outlier = blobs(2_000, 6, 5);
    outlier.slice_mut(s![0, ..]).fill(1e7);
    check(&outlier, 9, None);
    check(&Array2::from_elem((300, 3), 2.5), 4, None);
    check(&(blobs(2_000, 6, 6) * 1e-12), 9, None);
}

#[test]
fn more_rows_than_a_chunk() {
    if !gpu() {
        return;
    }
    check(&blobs((1 << 18) + 777, 5, 7), 20, None);
}

#[test]
fn seeding_finds_the_blobs() {
    if !gpu() {
        return;
    }
    let x = blobs(7_000, 10, 8);
    let expected = KMeans::new(7).fit(x.view()).unwrap().inertia;
    for seed in 0..3 {
        let model = KMeans::new(7).random_state(seed);
        let fit = kmeans(&model, x.view(), None).unwrap();
        assert!(
            (fit.inertia - expected).abs() < 1e-6 * expected,
            "{} {expected}",
            fit.inertia
        );
        let again = kmeans(&model, x.view(), None).unwrap();
        assert_eq!(fit, again);
    }
    let random = KMeans::new(7)
        .init(KMeansInit::Random)
        .n_init(NInit::Count(10));
    let fit = kmeans(&random, x.view(), None).unwrap();
    assert!(fit.inertia < 1.2 * expected);
}

#[test]
fn rejects_bad_input() {
    let invalid =
        |r: Result<_, GpuError>| assert!(matches!(r, Err(GpuError::InvalidInput(_))), "{r:?}");
    invalid(kmeans(&KMeans::new(3), Array2::zeros((2, 2)).view(), None));
    invalid(kmeans(&KMeans::new(1), Array2::zeros((0, 2)).view(), None));
    invalid(kmeans(
        &KMeans::new(1),
        Array2::from_elem((2, 2), f64::NAN).view(),
        None,
    ));
    let mut large = Array2::zeros((4, 2));
    large[[0, 0]] = 1e30;
    invalid(kmeans(&KMeans::new(2), large.view(), None));
}
