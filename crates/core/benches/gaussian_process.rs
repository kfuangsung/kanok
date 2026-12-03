use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kanok_core::bayes_opt::{BayesOpt, Dimension};
use kanok_core::gaussian_process::{GaussianProcessRegressor, Hyperparameters, Kernel};
use ndarray::{Array1, Array2};

/// xorshift64*, enough for synthetic data.
struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n × 5` features in [0, 1) and a smooth target with noise.
fn data(n: usize) -> (Array2<f64>, Array1<f64>) {
    let mut rng = Rng(1);
    let x = Array2::from_shape_simple_fn((n, 5), || rng.unit());
    let y = x
        .rows()
        .into_iter()
        .map(|r| (4. * r[0]).sin() + r[1] * r[2] + 0.1 * rng.unit())
        .collect();
    (x, y)
}

fn gaussian_process(c: &mut Criterion) {
    let mut g = c.benchmark_group("gaussian_process");
    g.sample_size(20);
    let gp = GaussianProcessRegressor::new(Kernel::Matern52)
        .hyperparameters(Hyperparameters {
            variance: 1.,
            length_scale: vec![1.],
            noise: 0.01,
        })
        .ard(true)
        .optimize(false);
    for n in [100, 500, 1_000] {
        let (x, y) = data(n);
        let model = gp.fit(x.view(), y.view()).unwrap();
        g.bench_function(BenchmarkId::new("likelihood_and_gradient", n), |b| {
            b.iter(|| {
                model
                    .log_marginal_likelihood_at(black_box(model.theta.view()))
                    .unwrap()
            })
        });
        let (test, _) = data(1_000);
        g.bench_function(BenchmarkId::new("predict_std_1000_rows", n), |b| {
            b.iter(|| model.predict_std(black_box(test.view()), true).unwrap())
        });
    }
    for n in [30, 100] {
        let (x, y) = data(n);
        let mut opt = BayesOpt::new(vec![Dimension::uniform(0., 1.); 5]);
        for (row, v) in x.rows().into_iter().zip(&y) {
            opt.tell(row.as_slice().unwrap(), *v).unwrap();
        }
        g.bench_function(BenchmarkId::new("bayes_opt_ask", n), |b| {
            b.iter(|| opt.clone().ask().unwrap()) // the suggestion isn't kept in `opt`
        });
    }
    g.finish();
}

criterion_group!(benches, gaussian_process);
criterion_main!(benches);
