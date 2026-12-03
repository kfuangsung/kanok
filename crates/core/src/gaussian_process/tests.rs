use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, array};

use super::*;
use crate::rng::Rng;

const KERNELS: [Kernel; 4] = [
    Kernel::Rbf,
    Kernel::Matern12,
    Kernel::Matern32,
    Kernel::Matern52,
];

fn data(n: usize, d: usize) -> (Array2<f64>, Array1<f64>) {
    let mut rng = Rng::new(3);
    let x = Array2::from_shape_simple_fn((n, d), || 4. * rng.next_f64() - 2.);
    let y = Array1::from_shape_fn(n, |i| {
        (1.5 * x[(i, 0)]).sin() + 0.3 * x[(i, d - 1)] + 0.05 * rng.normal()
    });
    (x, y)
}

fn hyper(variance: f64, length_scale: &[f64], noise: f64) -> Hyperparameters {
    Hyperparameters {
        variance,
        length_scale: length_scale.to_vec(),
        noise,
    }
}

#[test]
fn one_point_by_hand() {
    // K = 2 + 0.5; k(x, X) = 2 e^{-1/2} at distance 1.
    let x = array![[0.]];
    let m = GaussianProcessRegressor::new(Kernel::Rbf)
        .hyperparameters(hyper(2., &[1.], 0.5))
        .alpha(0.)
        .optimize(false)
        .fit(x.view(), array![3.].view())
        .unwrap();
    let k = 2. * (-0.5f64).exp();
    let (mean, std) = m.predict_std(array![[1.]].view(), false).unwrap();
    assert_abs_diff_eq!(mean[0], k * 3. / 2.5, epsilon = 1e-14);
    assert_abs_diff_eq!(std[0].powi(2), 2. - k * k / 2.5, epsilon = 1e-14);
    let (_, noisy) = m.predict_std(array![[1.]].view(), true).unwrap();
    assert_abs_diff_eq!(noisy[0].powi(2), 2.5 - k * k / 2.5, epsilon = 1e-14);
    let lml = -0.5 * (9. / 2.5 + 2.5f64.ln() + (2. * std::f64::consts::PI).ln());
    assert_abs_diff_eq!(m.log_marginal_likelihood, lml, epsilon = 1e-14);
}

#[test]
fn two_points_by_hand() {
    // K = [[1.1, e], [e, 1.1]] with e = exp(-2) for Matern-1/2 at distance 2.
    let e = (-2f64).exp();
    let m = GaussianProcessRegressor::new(Kernel::Matern12)
        .hyperparameters(hyper(1., &[1.], 0.1))
        .alpha(0.)
        .optimize(false)
        .fit(array![[0.], [2.]].view(), array![1., -1.].view())
        .unwrap();
    // y is an eigenvector of K with eigenvalue 1.1 − e.
    assert_abs_diff_eq!(
        m.dual_coef,
        array![1. / (1.1 - e), -1. / (1.1 - e)],
        epsilon = 1e-13
    );
    // Halfway the mean cancels.
    let (mean, cov) = m.predict_cov(array![[1.], [0.]].view(), false).unwrap();
    assert_abs_diff_eq!(mean[0], 0., epsilon = 1e-14);
    let h = (-1f64).exp();
    assert_abs_diff_eq!(cov[(0, 0)], 1. - 2. * h * h / (1.1 + e), epsilon = 1e-13);
    assert_abs_diff_eq!(cov[(0, 1)], cov[(1, 0)], epsilon = 0.);
}

#[test]
fn likelihood_gradient_matches_differences() {
    // Both below and above the threading threshold.
    for n in [25, 150] {
        let (x, y) = data(n, 3);
        for kernel in KERNELS {
            for ard in [false, true] {
                let m = GaussianProcessRegressor::new(kernel)
                    .hyperparameters(hyper(1.3, &[0.8], 0.02))
                    .ard(ard)
                    .optimize(false)
                    .fit(x.view(), y.view())
                    .unwrap();
                assert_eq!(m.theta.len(), if ard { 5 } else { 3 });
                let (value, grad) = m.log_marginal_likelihood_at(m.theta.view()).unwrap();
                assert_abs_diff_eq!(value, m.log_marginal_likelihood, epsilon = 1e-9);
                for i in 0..grad.len() {
                    let at = |h: f64| {
                        let mut t = m.theta.clone();
                        t[i] += h;
                        m.log_marginal_likelihood_at(t.view()).unwrap().0
                    };
                    let h = 1e-5;
                    let want = (at(h) - at(-h)) / (2. * h);
                    assert_abs_diff_eq!(grad[i], want, epsilon = 1e-5 * want.abs().max(1.));
                }
            }
        }
    }
}

#[test]
fn input_gradient_matches_differences() {
    let (x, y) = data(30, 3);
    let y = 5. * &y + 100.;
    for kernel in KERNELS {
        for ls in [&[0.9][..], &[0.5, 1., 2.]] {
            let m = GaussianProcessRegressor::new(kernel)
                .hyperparameters(hyper(1.3, ls, 0.01))
                .normalize_y(true)
                .optimize(false)
                .fit(x.view(), y.view())
                .unwrap();
            let p = [0.3, -0.4, 1.1];
            let res = m.predict_with_gradient(&p).unwrap();
            let row = Array2::from_shape_vec((1, 3), p.to_vec()).unwrap();
            let (mean, std) = m.predict_std(row.view(), false).unwrap();
            assert_abs_diff_eq!(res.mean, mean[0], epsilon = 1e-10);
            assert_abs_diff_eq!(res.var, std[0].powi(2), epsilon = 1e-10);
            for j in 0..3 {
                let at = |h: f64| {
                    let mut q = p;
                    q[j] += h;
                    let r = m.predict_with_gradient(&q).unwrap();
                    (r.mean, r.var)
                };
                let h = 1e-5;
                let (up, down) = (at(h), at(-h));
                let (dm, dv) = ((up.0 - down.0) / (2. * h), (up.1 - down.1) / (2. * h));
                assert_abs_diff_eq!(res.mean_grad[j], dm, epsilon = 1e-5 * dm.abs().max(1.));
                assert_abs_diff_eq!(res.var_grad[j], dv, epsilon = 1e-5 * dv.abs().max(1.));
            }
        }
    }
}

#[test]
fn interpolates_and_returns_to_the_prior() {
    let (x, y) = data(20, 2);
    for kernel in KERNELS {
        let m = GaussianProcessRegressor::new(kernel)
            .hyperparameters(hyper(1.7, &[0.5], 0.))
            .optimize(false)
            .fit(x.view(), y.view())
            .unwrap();
        let (mean, std) = m.predict_std(x.view(), false).unwrap();
        assert_abs_diff_eq!(mean, y, epsilon = 1e-5);
        assert!(std.iter().all(|s| *s < 2e-4), "{std}");
        let far = array![[1e3, 1e3]];
        let (mean, std) = m.predict_std(far.view(), false).unwrap();
        assert_abs_diff_eq!(mean[0], 0., epsilon = 1e-12);
        assert_abs_diff_eq!(std[0].powi(2), 1.7, epsilon = 1e-12);
    }
}

#[test]
fn fitting_reaches_a_stationary_point_within_bounds() {
    let (x, y) = data(60, 3);
    for kernel in KERNELS {
        let gp = GaussianProcessRegressor::new(kernel)
            .hyperparameters(hyper(1., &[1.], 0.1))
            .ard(true)
            .length_scale_bounds(Bounds::Range(0.1, 50.));
        let m = gp.fit(x.view(), y.view()).unwrap();
        assert!(m.converged);
        let (value, grad) = m.log_marginal_likelihood_at(m.theta.view()).unwrap();
        assert_abs_diff_eq!(value, m.log_marginal_likelihood, epsilon = 1e-9);
        let bounds: Vec<(f64, f64)> = (0..5)
            .map(|i| {
                if (1..4).contains(&i) {
                    (0.1f64, 50f64)
                } else {
                    (1e-5, 1e5)
                }
            })
            .map(|(a, b)| (a.ln(), b.ln()))
            .collect();
        let pg = crate::optim::projected_gradient(&m.theta, &(-grad), &bounds);
        assert!(crate::optim::max_abs(&pg) < 1e-3, "{kernel:?} {pg}");
        assert!(
            m.log_marginal_likelihood
                > gp.clone()
                    .optimize(false)
                    .fit(x.view(), y.view())
                    .unwrap()
                    .log_marginal_likelihood
        );
        // Restarts never make it worse.
        let more = gp.n_restarts(3).fit(x.view(), y.view()).unwrap();
        assert!(more.log_marginal_likelihood >= m.log_marginal_likelihood);
    }
}

#[test]
fn fixed_hyperparameters_are_kept() {
    let (x, y) = data(30, 2);
    let m = GaussianProcessRegressor::new(Kernel::Matern52)
        .hyperparameters(hyper(2., &[1.], 0.05))
        .variance_bounds(Bounds::Fixed)
        .noise_bounds(Bounds::Fixed)
        .fit(x.view(), y.view())
        .unwrap();
    assert_eq!(m.theta.len(), 1);
    assert_eq!(
        (m.hyperparameters.variance, m.hyperparameters.noise),
        (2., 0.05)
    );
    assert!(m.hyperparameters.length_scale[0] != 1.);
    // Everything fixed: nothing to optimize.
    let m = GaussianProcessRegressor::new(Kernel::Rbf)
        .variance_bounds(Bounds::Fixed)
        .length_scale_bounds(Bounds::Fixed)
        .fit(x.view(), y.view())
        .unwrap();
    assert_eq!(m.theta.len(), 0);
    assert_eq!(m.hyperparameters, hyper(1., &[1.], 0.));
}

#[test]
fn rejects_bad_input() {
    let (x, y) = data(10, 2);
    let gp = GaussianProcessRegressor::new(Kernel::Rbf);
    let bad = [
        gp.clone().alpha(-1.),
        gp.clone().hyperparameters(hyper(0., &[1.], 0.)),
        gp.clone().hyperparameters(hyper(1., &[-1.], 0.)),
        gp.clone().hyperparameters(hyper(1., &[1.], -1.)),
        gp.clone().hyperparameters(hyper(1., &[1.; 3], 0.)),
        gp.clone().hyperparameters(hyper(1., &[], 0.)),
        gp.clone().variance_bounds(Bounds::Range(2., 1.)),
        gp.clone().noise_bounds(Bounds::Range(0., 1.)),
    ];
    for gp in bad {
        assert!(gp.fit(x.view(), y.view()).is_err(), "{gp:?}");
    }
    let m = gp.fit(x.view(), y.view()).unwrap();
    assert!(m.predict(array![[1.]].view()).is_err());
    assert!(m.predict_with_gradient(&[1., f64::NAN]).is_err());
    assert!(m.log_marginal_likelihood_at(array![0.].view()).is_err());
    // Duplicate rows without jitter or noise: singular.
    let dup = array![[1.], [1.]];
    let err = gp
        .alpha(0.)
        .optimize(false)
        .fit(dup.view(), array![0., 1.].view());
    assert!(matches!(err, Err(crate::KanokError::Numerical(_))));
}

#[test]
fn constant_targets() {
    let (x, _) = data(10, 2);
    let y = Array1::from_elem(10, 1e6 + 0.1);
    let m = GaussianProcessRegressor::new(Kernel::Rbf)
        .normalize_y(true)
        .fit(x.view(), y.view())
        .unwrap();
    assert_abs_diff_eq!(m.predict(x.view()).unwrap(), y, epsilon = 1e-6);
}
