mod common;

use common::gpu;
use kanok_core::retrieval::best_in;
use kanok_gpu::{FlatIndex, GpuError, Metric};
use ndarray::{Array2, Axis, concatenate, s};

fn matrix(n: usize, d: usize, seed: u64) -> Array2<f32> {
    let mut state = seed.wrapping_mul(2).wrapping_add(1);
    Array2::from_shape_simple_fn((n, d), || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    })
}

fn unit(x: &Array2<f32>) -> Array2<f32> {
    let mut x = x.clone();
    for mut r in x.rows_mut() {
        let n = r.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        if n > 0. {
            r.mapv_inplace(|v| (f64::from(v) / n) as f32);
        }
    }
    x
}

/// Every hit must be the CPU's, id and score.
fn check(index: &FlatIndex, data: &Array2<f32>, queries: &Array2<f32>, k: usize) {
    let (data, q) = match index.metric() {
        Metric::Cosine => (unit(data), unit(queries)),
        Metric::Euclidean => (data.clone(), queries.clone()),
    };
    let got = index.search_batch(queries.view(), k).unwrap();
    assert_eq!(got.len(), queries.nrows());
    for (q, got) in q.rows().into_iter().zip(got) {
        let all = std::iter::once(0..data.nrows());
        let want = best_in(index.metric(), data.view(), q.to_slice().unwrap(), all, k);
        assert_eq!(got, want, "n={} k={k}", data.nrows());
    }
}

fn build(metric: Metric, data: &Array2<f32>) -> FlatIndex {
    let mut index = FlatIndex::new(data.ncols(), metric).unwrap();
    index.add(data.view()).unwrap();
    assert_eq!(index.len(), data.nrows());
    index
}

#[test]
fn same_hits_as_the_cpu() {
    if !gpu() {
        return;
    }
    for metric in [Metric::Cosine, Metric::Euclidean] {
        for (n, d) in [
            (1, 1),
            (127, 3),
            (128, 16),
            (129, 17),
            (5_000, 40),
            (20_001, 100),
        ] {
            let data = matrix(n, d, 1) + 0.2;
            let index = build(metric, &data);
            for (m, k) in [(1, 1), (65, 10), (3, 200)] {
                check(&index, &data, &matrix(m, d, 2), k);
            }
        }
    }
}

#[test]
fn ties_duplicates_zeros_and_negative_scores() {
    if !gpu() {
        return;
    }
    // Only a few different rows, so every score is tied many times.
    let few = matrix(5, 12, 3);
    let data = Array2::from_shape_fn((3_000, 12), |(i, j)| few[[i % 5, j]]);
    // All scores negative: zeros in the padding of the last block would win.
    let negative = matrix(3_001, 12, 4).mapv(|v| v.abs() + 0.1);
    let queries = matrix(20, 12, 5).mapv(|v| -v.abs() - 0.1);
    let mut zeros = data.clone();
    zeros.slice_mut(s![100..200, ..]).fill(0.);
    for metric in [Metric::Cosine, Metric::Euclidean] {
        check(&build(metric, &data), &data, &matrix(20, 12, 6), 10);
        check(&build(metric, &negative), &negative, &queries, 10);
        check(&build(metric, &zeros), &zeros, &queries, 7);
    }
}

#[test]
fn far_from_the_origin() {
    if !gpu() {
        return;
    }
    // Distances are tiny next to the lengths: rounding on the GPU hides the order.
    let data = matrix(4_000, 8, 7) + 1_000.;
    check(
        &build(Metric::Euclidean, &data),
        &data,
        &(matrix(30, 8, 8) + 1_000.),
        10,
    );
}

#[test]
fn adding_in_parts() {
    if !gpu() {
        return;
    }
    let data = matrix(10_000, 20, 9);
    for metric in [Metric::Cosine, Metric::Euclidean] {
        let mut index = FlatIndex::new(20, metric).unwrap();
        for part in [0..1, 1..200, 200..200, 200..7_000, 7_000..10_000] {
            index.add(data.slice(s![part, ..])).unwrap();
        }
        check(&index, &data, &matrix(40, 20, 10), 10);
    }
    // Across the size of a chunk on the GPU.
    let big = matrix((1 << 18) + 1_000, 4, 11);
    check(&build(Metric::Euclidean, &big), &big, &matrix(5, 4, 12), 10);
    let mut index = build(Metric::Euclidean, &big);
    let more = matrix(500, 4, 13);
    index.add(more.view()).unwrap();
    let all = concatenate![Axis(0), big, more];
    check(&index, &all, &matrix(5, 4, 14), 10);
}

#[test]
fn many_queries_in_batches() {
    if !gpu() {
        return;
    }
    let data = matrix(3_000, 10, 15);
    check(
        &build(Metric::Cosine, &data),
        &data,
        &matrix(9_000, 10, 16),
        3,
    );
}

#[test]
fn rejects_bad_input_and_handles_empty() {
    assert!(FlatIndex::new(0, Metric::Cosine).is_err());
    let mut index = FlatIndex::new(3, Metric::Cosine).unwrap();
    let invalid = |r: Result<(), GpuError>| assert!(matches!(r, Err(GpuError::InvalidInput(_))));
    invalid(index.add(Array2::zeros((2, 4)).view()));
    invalid(index.add(Array2::from_elem((2, 3), f32::NAN).view()));
    assert!(index.is_empty());
    assert_eq!(
        index.search_batch(Array2::zeros((2, 3)).view(), 5).unwrap(),
        vec![vec![], vec![]]
    );
    assert!(index.search_batch(Array2::zeros((2, 4)).view(), 5).is_err());
    if gpu() {
        index.add(matrix(300, 3, 17).view()).unwrap();
        assert_eq!(
            index
                .search_batch(Array2::zeros((0, 3)).view(), 5)
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            index.search_batch(matrix(2, 3, 1).view(), 0).unwrap(),
            vec![vec![], vec![]]
        );
        let nan = Array2::from_elem((1, 3), f32::NAN);
        assert!(index.search_batch(nan.view(), 5).is_err());
    }
}
