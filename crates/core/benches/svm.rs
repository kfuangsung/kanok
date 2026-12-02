use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kanok_core::svm::{Kernel, Svc, Svr};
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

/// `n × 20` features in [-1, 1), a nonlinear target and binary labels from it.
fn data(n: usize) -> (Array2<f64>, Array1<f64>, Array1<u32>) {
    let mut rng = Rng(1);
    let x = Array2::from_shape_simple_fn((n, 20), || rng.unit());
    let y: Array1<f64> = x
        .rows()
        .into_iter()
        .map(|r| (3. * r[0]).sin() + r[1] * r[2] + 0.5 * r[3] + 0.2 * rng.unit())
        .collect();
    let labels = y.mapv(|v| u32::from(v > 0.));
    (x, y, labels)
}

fn svm(c: &mut Criterion) {
    let mut g = c.benchmark_group("svm");
    g.sample_size(10);
    let rbf = Kernel::Rbf { gamma: 0.15 };
    for n in [2_000, 10_000] {
        let (x, _, labels) = data(n);
        g.bench_function(BenchmarkId::new("svc_rbf_fit_x20", n), |b| {
            b.iter(|| {
                Svc::new()
                    .kernel(rbf)
                    .fit(black_box(x.view()), labels.view())
                    .unwrap()
            })
        });
        let model = Svc::new().kernel(rbf).fit(x.view(), labels.view()).unwrap();
        g.bench_function(BenchmarkId::new("svc_rbf_predict_x20", n), |b| {
            b.iter(|| model.predict(black_box(x.view())).unwrap())
        });
    }
    let (x, y, _) = data(2_000);
    g.bench_function(BenchmarkId::new("svr_rbf_fit_x20", 2_000), |b| {
        b.iter(|| {
            Svr::new()
                .kernel(rbf)
                .fit(black_box(x.view()), y.view())
                .unwrap()
        })
    });
    g.finish();
}

criterion_group!(benches, svm);
criterion_main!(benches);
