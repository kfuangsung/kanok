use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kanok_core::lightgbm::{LgbmClassifier, LgbmRegressor};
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

/// `n × d` features in [-1, 1) and a nonlinear target.
fn data(n: usize, d: usize) -> (Array2<f32>, Array1<f64>) {
    let mut rng = Rng(1);
    let x = Array2::from_shape_simple_fn((n, d), || rng.unit() as f32);
    let y = x
        .rows()
        .into_iter()
        .map(|r| f64::from((3. * r[0]).sin() + r[1] * r[2] + 0.5 * r[3]) + 0.1 * rng.unit())
        .collect();
    (x, y)
}

fn lightgbm(c: &mut Criterion) {
    let mut g = c.benchmark_group("lightgbm");
    g.sample_size(10);
    for (n, d) in [(20_000, 20), (100_000, 50), (500_000, 20), (20_000, 500)] {
        let (x, y) = data(n, d);
        let size = format!("{n}x{d}");
        g.bench_function(BenchmarkId::new("regressor_fit", &size), |b| {
            b.iter(|| LgbmRegressor::new().fit(black_box(x.view()), y.view()))
        });
    }
    let (x, y) = data(100_000, 20);
    let labels = y.mapv(|v| ((v + 2.) * 1.25).clamp(0., 4.) as u32);
    g.bench_function("classifier_fit/5 classes, 100000x20", |b| {
        b.iter(|| LgbmClassifier::new().fit(black_box(x.view()), labels.view()))
    });
    let m = LgbmRegressor::new().fit(x.view(), y.view()).unwrap();
    g.bench_function("predict/100000x20", |b| {
        b.iter(|| m.predict(black_box(x.view())))
    });
    g.finish();
}

criterion_group!(benches, lightgbm);
criterion_main!(benches);
