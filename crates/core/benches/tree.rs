use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kanok_core::ensemble::{
    GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier,
    RandomForestRegressor,
};
use kanok_core::tree::{DecisionTreeClassifier, DecisionTreeRegressor};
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

/// `n × d` features in [-1, 1), a nonlinear target and binary labels from it.
fn data(n: usize, d: usize, seed: u64) -> (Array2<f32>, Array1<f64>, Array1<u32>) {
    let mut rng = Rng(seed);
    let x = Array2::from_shape_simple_fn((n, d), || rng.unit() as f32);
    let y: Array1<f64> = x
        .rows()
        .into_iter()
        .map(|r| {
            let r = r.mapv(f64::from);
            (3. * r[0]).sin() + r[1] * r[2] + 0.5 * r[3] + 0.1 * rng.unit()
        })
        .collect();
    let labels = y.mapv(|v| u32::from(v > 0.));
    (x, y, labels)
}

fn trees(c: &mut Criterion) {
    let mut g = c.benchmark_group("tree");
    g.sample_size(10);
    let (x, y, labels) = data(100_000, 20, 1);
    let size = "100000x20";
    g.bench_function(BenchmarkId::new("decision_tree_regressor", size), |b| {
        b.iter(|| {
            DecisionTreeRegressor::new()
                .fit(black_box(x.view()), y.view())
                .unwrap()
        })
    });
    g.bench_function(BenchmarkId::new("decision_tree_classifier", size), |b| {
        b.iter(|| {
            DecisionTreeClassifier::new()
                .fit(black_box(x.view()), labels.view())
                .unwrap()
        })
    });
    g.finish();
}

fn ensembles(c: &mut Criterion) {
    let mut g = c.benchmark_group("ensemble");
    g.sample_size(10);
    let (x, y, labels) = data(20_000, 20, 2);
    let size = "20000x20";
    g.bench_function(BenchmarkId::new("random_forest_regressor_100", size), |b| {
        b.iter(|| {
            RandomForestRegressor::new()
                .fit(black_box(x.view()), y.view())
                .unwrap()
        })
    });
    g.bench_function(
        BenchmarkId::new("random_forest_classifier_100", size),
        |b| {
            b.iter(|| {
                RandomForestClassifier::new()
                    .fit(black_box(x.view()), labels.view())
                    .unwrap()
            })
        },
    );
    g.bench_function(
        BenchmarkId::new("gradient_boosting_regressor_100", size),
        |b| {
            b.iter(|| {
                GradientBoostingRegressor::new()
                    .fit(black_box(x.view()), y.view())
                    .unwrap()
            })
        },
    );
    g.bench_function(
        BenchmarkId::new("gradient_boosting_classifier_100", size),
        |b| {
            b.iter(|| {
                GradientBoostingClassifier::new()
                    .fit(black_box(x.view()), labels.view())
                    .unwrap()
            })
        },
    );
    g.finish();
}

criterion_group!(benches, trees, ensembles);
criterion_main!(benches);
