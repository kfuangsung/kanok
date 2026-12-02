use super::kernel::Kernel;
use super::smo::{Problem, SolverOptions, solve};
use super::*;
use crate::linear_model::testdata::uniform;
use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, array};

fn data(n: usize, d: usize, classes: u32, seed: u64) -> (Array2<f64>, Array1<u32>) {
    let mut next = uniform(seed);
    let x = Array2::from_shape_simple_fn((n, d), &mut next);
    let y = x
        .rows()
        .into_iter()
        .map(|r| {
            let s = r[0] * r[0] + r[1] + 0.4 * next();
            (((s + 1.) / 2.2 * f64::from(classes)).max(0.) as u32).min(classes - 1)
        })
        .collect();
    (x, y)
}

#[test]
fn two_points_by_hand() {
    // Points ±1 on a line: f(x) = x, with β = ±½ (well inside C = 1).
    let x = array![[1.], [-1.]];
    let m = Svc::new()
        .kernel(Kernel::Linear)
        .fit(x.view(), array![0u32, 1].view())
        .unwrap();
    assert_abs_diff_eq!(m.dual_coef, array![[0.5, -0.5]], epsilon = 1e-12);
    assert_abs_diff_eq!(m.intercept[0], 0., epsilon = 1e-12);
    let dec = m.decision_ovo(array![[3.], [-2.]].view()).unwrap();
    assert_abs_diff_eq!(dec, array![[3.], [-2.]], epsilon = 1e-12);
    // With C = 0.1 both coefficients sit on the bound.
    let m = Svc::new()
        .kernel(Kernel::Linear)
        .c(0.1)
        .fit(x.view(), array![0u32, 1].view())
        .unwrap();
    assert_eq!(m.dual_coef, array![[0.1, -0.1]]);
}

#[test]
fn xor_needs_a_kernel() {
    let x = array![[0., 0.], [1., 1.], [0., 1.], [1., 0.]];
    let y = array![0u32, 0, 1, 1];
    let m = Svc::new()
        .c(10.)
        .tol(1e-10)
        .fit(x.view(), y.view())
        .unwrap();
    assert_eq!(m.predict(x.view()).unwrap().to_vec(), vec![0, 0, 1, 1]);
    // By symmetry every |β| equals 1 / (1 + e⁻² − 2e⁻¹) and the margin is exactly 1.
    let expected = 1. / (1. + (-2f64).exp() - 2. * (-1f64).exp());
    assert!(
        m.dual_coef
            .iter()
            .all(|b| (b.abs() - expected).abs() < 1e-9)
    );
    let dec = m.decision_ovo(x.view()).unwrap();
    assert_abs_diff_eq!(dec, array![[1.], [1.], [-1.], [-1.]], epsilon = 1e-9);
}

/// A binary problem over `x`, its solution, and the KKT violation recomputed
/// from scratch.
fn solve_binary(
    x: &Array2<f64>,
    y: &Array1<u32>,
    cache_mb: f64,
    shrinking: bool,
) -> (Vec<f64>, f64, f64) {
    let sign: Vec<f64> = y.iter().map(|&c| if c == 0 { 1. } else { -1. }).collect();
    let p = Problem {
        x: x.iter().copied().collect(),
        d: x.ncols(),
        q: sign.iter().map(|s| -s).collect(),
        lo: sign
            .iter()
            .map(|&s| if s > 0. { 0. } else { -2. })
            .collect(),
        hi: sign.iter().map(|&s| if s > 0. { 2. } else { 0. }).collect(),
    };
    let kernel = Kernel::Rbf { gamma: 0.8 };
    let options = SolverOptions {
        kernel,
        tol: 1e-9,
        max_iter: None,
        cache_mb,
        shrinking,
    };
    let s = solve(&p, &options).unwrap();
    assert!(s.converged);
    let (mut up, mut low) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for t in 0..x.nrows() {
        let f: f64 = p.q[t]
            + (0..x.nrows())
                .map(|j| {
                    s.beta[j]
                        * kernel.eval(x.row(t).as_slice().unwrap(), x.row(j).as_slice().unwrap())
                })
                .sum::<f64>();
        assert!(s.beta[t] >= p.lo[t] && s.beta[t] <= p.hi[t]);
        if s.beta[t] < p.hi[t] {
            up = up.max(-f);
        }
        if s.beta[t] > p.lo[t] {
            low = low.max(f);
        }
    }
    (s.beta.clone(), s.rho, up + low)
}

#[test]
fn solution_is_feasible_and_optimal() {
    // Large enough to shrink many times.
    let (x, y) = data(1500, 3, 2, 1);
    let (plain, rho, violation) = solve_binary(&x, &y, 200., false);
    let (shrunk, rho_s, violation_s) = solve_binary(&x, &y, 200., true);
    for (beta, v) in [(&plain, violation), (&shrunk, violation_s)] {
        assert!(beta.iter().sum::<f64>().abs() < 1e-11);
        assert!(v < 2e-9, "{v}");
        assert!(beta.contains(&0.) && beta.iter().any(|b| b.abs() == 2.));
    }
    // Shrinking changes the path, not the (unique) solution.
    assert_abs_diff_eq!(rho, rho_s, epsilon = 1e-8);
    assert_abs_diff_eq!(Array1::from(plain), Array1::from(shrunk), epsilon = 1e-5);
}

#[test]
fn cache_size_and_threads_do_not_change_the_result() {
    let (x, y) = data(300, 3, 2, 2);
    // 1e-9 MiB is clamped to the two rows a step needs.
    for shrinking in [false, true] {
        let tiny = solve_binary(&x, &y, 1e-9, shrinking);
        assert_eq!(tiny, solve_binary(&x, &y, 200., shrinking));
    }

    let (x, y) = data(3000, 30, 3, 3); // large enough for parallel rows
    let fit = || {
        let m = Svc::new()
            .kernel(Kernel::Rbf { gamma: 0.1 })
            .fit(x.view(), y.view())
            .unwrap();
        let dec = m.decision_ovr(x.view()).unwrap();
        (m, dec)
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    assert_eq!(fit(), pool.install(fit));
}

#[test]
fn multiclass_layout_and_votes() {
    let (x, y) = data(300, 2, 3, 4);
    let m = Svc::new()
        .kernel(Kernel::Rbf { gamma: 2. })
        .c(10.)
        .fit(x.view(), y.view())
        .unwrap();
    assert_eq!(m.n_classes(), 3);
    assert_eq!(m.intercept.len(), 3);
    assert_eq!(m.dual_coef.dim(), (2, m.support.len()));
    // Support vectors are grouped by class, in order within each class.
    let mut at = 0;
    for (c, &count) in m.n_support.iter().enumerate() {
        let group = &m.support[at..at + count];
        assert!(group.iter().all(|&i| y[i] as usize == c));
        assert!(group.is_sorted());
        at += count;
    }
    // The pairwise model of classes 0 and 1 is the binary model on those rows.
    let idx: Vec<usize> = (0..300).filter(|&i| y[i] < 2).collect();
    let binary = Svc::new()
        .kernel(Kernel::Rbf { gamma: 2. })
        .c(10.)
        .fit(
            x.select(ndarray::Axis(0), &idx).view(),
            y.select(ndarray::Axis(0), &idx).view(),
        )
        .unwrap();
    assert_abs_diff_eq!(
        m.decision_ovo(x.view()).unwrap().column(0).to_owned(),
        binary.decision_ovo(x.view()).unwrap().column(0).to_owned(),
        epsilon = 1e-10
    );
    let pred = m.predict(x.view()).unwrap();
    let right = pred
        .iter()
        .zip(&y)
        .filter(|(p, t)| **p == **t as usize)
        .count();
    assert!(right > 230, "{right}");
}

#[test]
fn zero_weights_drop_samples() {
    let (x, y) = data(120, 2, 2, 5);
    let w = Array1::from_shape_fn(120, |i| if i % 3 == 0 { 0. } else { 1. });
    let keep: Vec<usize> = (0..120).filter(|i| i % 3 != 0).collect();
    let a = Svc::new()
        .fit_weighted(x.view(), y.view(), Some(w.view()))
        .unwrap();
    let b = Svc::new()
        .fit(
            x.select(ndarray::Axis(0), &keep).view(),
            y.select(ndarray::Axis(0), &keep).view(),
        )
        .unwrap();
    assert_eq!(a.dual_coef, b.dual_coef);
    let mapped: Vec<usize> = b.support.iter().map(|&i| keep[i]).collect();
    assert_eq!(a.support, mapped);
}

#[test]
fn max_iter_and_errors() {
    let (x, y) = data(100, 2, 2, 6);
    let m = Svc::new()
        .max_iter(Some(3))
        .fit(x.view(), y.view())
        .unwrap();
    assert!(!m.converged && m.n_iter == vec![3]);
    let svc = Svc::new();
    assert!(svc.clone().c(0.).fit(x.view(), y.view()).is_err());
    assert!(svc.clone().tol(0.).fit(x.view(), y.view()).is_err());
    assert!(
        svc.clone()
            .kernel(Kernel::Rbf { gamma: -1. })
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(svc.fit(x.view(), Array1::zeros(100).view()).is_err());
    let only_one_class = y.mapv(|c| f64::from(c == 0));
    assert!(
        svc.fit_weighted(x.view(), y.view(), Some(only_one_class.view()))
            .is_err()
    );
    let overflow = Kernel::Poly {
        degree: 300,
        gamma: 1.,
        coef0: 1e3,
    };
    assert!(
        svc.clone()
            .kernel(overflow)
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(m.predict(Array2::zeros((1, 3)).view()).is_err());
}
