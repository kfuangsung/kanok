use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kanok_core::manifold::{Metric, Tsne, Umap};
use kanok_core::retrieval::Hnsw;
use ndarray::Array2;

/// xorshift64*, enough for synthetic data.
struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64 * 2. - 1.
    }
}

/// `n × d` points around 20 random centers.
fn blobs(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut rng = Rng(seed);
    let centers = Array2::from_shape_simple_fn((20, d), || 5. * rng.unit());
    Array2::from_shape_fn((n, d), |(i, j)| centers[[i % 20, j]] + rng.unit())
}

fn tsne(c: &mut Criterion) {
    let mut g = c.benchmark_group("tsne");
    g.sample_size(10);
    for n in [1_000, 10_000] {
        let x = blobs(n, 50, 1);
        g.bench_function(BenchmarkId::new("fit_x50", n), |b| {
            b.iter(|| Tsne::new().fit(black_box(x.view())).unwrap())
        });
    }
    g.finish();
}

fn umap(c: &mut Criterion) {
    let mut g = c.benchmark_group("umap");
    g.sample_size(10);
    for n in [1_000, 10_000] {
        let x = blobs(n, 50, 2);
        for (name, reproducible) in [("one_thread", true), ("parallel", false)] {
            g.bench_function(BenchmarkId::new(format!("fit_x50_{name}"), n), |b| {
                let umap = Umap::new().reproducible(reproducible);
                b.iter(|| umap.fit(black_box(x.view())).unwrap())
            });
        }
    }
    g.finish();
}

fn hnsw_build(c: &mut Criterion) {
    let mut g = c.benchmark_group("hnsw_euclidean");
    g.sample_size(10);
    let x = blobs(20_000, 50, 3).mapv(|v| v as f32);
    let new = || {
        let b = Hnsw::builder()
            .metric(Metric::Euclidean)
            .ef_construction(100);
        b.build(50).unwrap()
    };
    g.bench_function("add_20000x50", |b| {
        b.iter(|| new().add(black_box(x.view())).unwrap())
    });
    g.bench_function("add_parallel_20000x50", |b| {
        b.iter(|| new().add_parallel(black_box(x.view())).unwrap())
    });
    g.finish();
}

criterion_group!(benches, tsne, umap, hnsw_build);
criterion_main!(benches);
