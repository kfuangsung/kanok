use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kanok_core::cluster::KMeans;
use kanok_core::decomposition::{NComponents, Pca, SvdSolver};
use kanok_core::random_projection::{
    GaussianRandomProjection, ProjectionDim, SparseRandomProjection,
};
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
    let centers = Array2::from_shape_simple_fn((20, d), || 10. * rng.unit());
    Array2::from_shape_fn((n, d), |(i, j)| centers[[i % 20, j]] + rng.unit())
}

fn kmeans(c: &mut Criterion) {
    let mut g = c.benchmark_group("kmeans");
    g.sample_size(10);
    let x = blobs(100_000, 50, 1);
    for k in [8, 100] {
        g.bench_function(BenchmarkId::new("fit_100000x50", k), |b| {
            b.iter(|| KMeans::new(k).fit(black_box(x.view())).unwrap())
        });
    }
    g.finish();
}

fn pca(c: &mut Criterion) {
    let mut g = c.benchmark_group("pca");
    g.sample_size(10);
    let x = blobs(100_000, 200, 2);
    for (name, solver) in [
        ("covariance_eigh", SvdSolver::CovarianceEigh),
        ("full", SvdSolver::Full),
        ("randomized", SvdSolver::Randomized),
    ] {
        g.bench_function(BenchmarkId::new("fit_100000x200_k20", name), |b| {
            b.iter(|| {
                Pca::new(NComponents::Count(20))
                    .svd_solver(solver)
                    .fit(black_box(x.view()))
                    .unwrap()
            })
        });
    }
    g.finish();
}

fn projections(c: &mut Criterion) {
    let mut g = c.benchmark_group("random_projection");
    let x = blobs(10_000, 1024, 3);
    let gauss = GaussianRandomProjection::new(ProjectionDim::Count(256))
        .fit(x.view())
        .unwrap();
    let sparse = SparseRandomProjection::new(ProjectionDim::Count(256))
        .fit(x.view())
        .unwrap();
    g.bench_function("gaussian_transform_10000x1024_to_256", |b| {
        b.iter(|| gauss.transform(black_box(x.view())).unwrap())
    });
    g.bench_function("sparse_transform_10000x1024_to_256", |b| {
        b.iter(|| sparse.transform(black_box(x.view())).unwrap())
    });
    g.finish();
}

criterion_group!(benches, kmeans, pca, projections);
criterion_main!(benches);
