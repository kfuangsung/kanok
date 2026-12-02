use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kanok_core::linear_model::{Lasso, LinearRegression, LogisticRegression, Ridge};
use ndarray::{Array1, Array2};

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

/// `n × d` features, sparse true weights (every 4th feature), noisy targets.
fn data(n: usize, d: usize, seed: u64) -> (Array2<f64>, Array1<f64>, Array1<f64>) {
    let mut rng = Rng(seed);
    let x = Array2::from_shape_simple_fn((n, d), || rng.unit());
    let w = Array1::from_shape_fn(d, |j| {
        if j % 4 == 0 {
            1. + j as f64 / d as f64
        } else {
            0.
        }
    });
    let z = x.dot(&w);
    let y = &z + &Array1::from_shape_simple_fn(n, || 0.1 * rng.unit());
    let labels = z.mapv(|v| if v + 0.3 * rng.unit() > 0. { 1. } else { 0. });
    (x, y, labels)
}

fn linear_models(c: &mut Criterion) {
    let mut g = c.benchmark_group("linear_model");
    g.sample_size(10);
    for &(n, d) in &[(10_000, 100), (100_000, 100)] {
        let (x, y, labels) = data(n, d, 1);
        let size = format!("{n}x{d}");
        g.bench_function(BenchmarkId::new("linear_regression", &size), |b| {
            b.iter(|| {
                LinearRegression::new()
                    .fit(black_box(x.view()), y.view())
                    .unwrap()
            })
        });
        g.bench_function(BenchmarkId::new("ridge", &size), |b| {
            b.iter(|| Ridge::new().fit(black_box(x.view()), y.view()).unwrap())
        });
        g.bench_function(BenchmarkId::new("lasso_alpha_0.01", &size), |b| {
            b.iter(|| {
                Lasso::new()
                    .alpha(0.01)
                    .fit(black_box(x.view()), y.view())
                    .unwrap()
            })
        });
        g.bench_function(BenchmarkId::new("logistic_newton", &size), |b| {
            b.iter(|| {
                LogisticRegression::new()
                    .fit(black_box(x.view()), labels.view())
                    .unwrap()
            })
        });
    }
    g.finish();
}

criterion_group!(benches, linear_models);
criterion_main!(benches);
