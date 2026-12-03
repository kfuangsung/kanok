use approx::{assert_abs_diff_eq, assert_relative_eq};

use super::acquisition::log_h;
use super::*;
use crate::gaussian_process::PointPrediction;

/// `(z, log h(z), Φ(z)/h(z))`, computed with mpmath at 60 digits.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const LOG_H: [(f64, f64, f64); 19] = [
    (10., 2.302585092994045684, 0.1),
    (3., 1.0987396653277077727, 0.33284096845179523558),
    (1., 0.080026218849306940029, 0.77663872520173925975),
    (0., -0.91893853320467274178, 1.2533141373155002512),
    (-0.5, -1.6205162643873199193, 1.5598731483480796712),
    (-1., -2.4851210257126413368, 1.9042712333296918229),
    (-1.000001, -2.4851229299842354987, 1.9042719553074502377),
    (-2., -4.7687835239171141569, 2.6794168839555859839),
    (-5., -16.744301162660990143, 5.3618162412880885298),
    (-10., -55.553122036122355927, 10.194383033412553306),
    (-20., -206.91783850942509785, 20.099262811101281775),
    (-24.9, -317.35848574266734362, 24.979936959471137651),
    (-25.1, -322.3744098724640665, 25.179305997377542484),
    (-30., -457.72465376059800405, 30.066446154162418902),
    (-38., -730.19618340211373916, 38.052522760041328294),
    (-100., -5010.1295788002497923, 100.01999400419586505),
    (-1000., -500014.73445209115845, 1000.001999994000042),
    (-1e5, -5000000023.9447894634, 100000.00001999999999),
    (-1e8, -5000000000000037.7603, 100000000.00000002),
];

#[test]
fn log_h_matches_high_precision_values() {
    for (z, value, ratio) in LOG_H {
        let (v, r) = log_h(z);
        assert_relative_eq!(v, value, max_relative = 1e-12, epsilon = 1e-12);
        assert_relative_eq!(r, ratio, max_relative = 1e-9);
    }
}

#[test]
fn log_h_is_continuous_where_formulas_switch() {
    for z in [-1., -25.] {
        let (a, b) = (log_h(z - 1e-9), log_h(z + 1e-9));
        assert_abs_diff_eq!(a.0, b.0, epsilon = 1e-6);
        assert_relative_eq!(a.1, b.1, max_relative = 1e-8);
    }
}

#[test]
fn acquisition_gradient_matches_differences() {
    // mean = 0.3 x, var = 0.5 + 0.2 x².
    let at = |x: f64| PointPrediction {
        mean: 0.3 * x,
        var: 0.5 + 0.2 * x * x,
        mean_grad: vec![0.3],
        var_grad: vec![0.4 * x],
    };
    for acq in [
        Acquisition::ExpectedImprovement { xi: 0.01 },
        Acquisition::LowerConfidenceBound { kappa: 1.96 },
    ] {
        for incumbent in [1., -0.5, -40.] {
            let (value, grad) = acq.value_and_gradient(&at(0.7), incumbent);
            let p = at(0.7);
            assert_relative_eq!(value, acq.value(p.mean, p.var.sqrt(), incumbent));
            let h = 1e-6;
            let f = |x| acq.value_and_gradient(&at(x), incumbent).0;
            assert_relative_eq!(
                grad[0],
                (f(0.7 + h) - f(0.7 - h)) / (2. * h),
                max_relative = 1e-5
            );
        }
    }
}

#[test]
fn latin_hypercube_has_one_point_per_slice() {
    let pts = latin_hypercube(17, 4, &mut Rng::new(5));
    for col in pts.columns() {
        let mut slices: Vec<usize> = col.iter().map(|v| (v * 17.) as usize).collect();
        slices.sort_unstable();
        assert_eq!(slices, (0..17).collect::<Vec<_>>());
    }
}

#[test]
fn dimension_maps_to_the_unit_interval_and_back() {
    for d in [
        Dimension::uniform(-2., 6.),
        Dimension::log_uniform(1e-6, 10.),
    ] {
        for u in [0., 0.25, 0.9, 1.] {
            assert_abs_diff_eq!(d.to_unit(d.from_unit(u)), u, epsilon = 1e-12);
            assert!(d.contains(d.from_unit(u)));
        }
        assert_eq!((d.from_unit(0.), d.to_unit(d.high)), (d.low, 1.));
    }
    assert_relative_eq!(
        Dimension::log_uniform(1e-4, 1.).from_unit(0.5),
        1e-2,
        max_relative = 1e-12
    );
}

fn branin(x: &[f64]) -> f64 {
    let (a, b) = (x[0], x[1]);
    let pi = std::f64::consts::PI;
    let q = b - 5.1 / (4. * pi * pi) * a * a + 5. / pi * a - 6.;
    q * q + 10. * (1. - 1. / (8. * pi)) * a.cos() + 10.
}

fn branin_space() -> Vec<Dimension> {
    vec![Dimension::uniform(-5., 10.), Dimension::uniform(0., 15.)]
}

#[test]
fn finds_the_minimum_of_branin() {
    for acq in [
        Acquisition::default(),
        Acquisition::LowerConfidenceBound { kappa: 1.96 },
    ] {
        for noise in [Noise::Estimate, Noise::Variance(0.)] {
            let mut opt = BayesOpt::new(branin_space())
                .acquisition(acq)
                .noise(noise)
                .random_state(1);
            for _ in 0..40 {
                let x = opt.ask().unwrap();
                opt.tell(&x, branin(&x)).unwrap();
            }
            let best = opt.best().unwrap().1;
            assert!(best < 0.397887 + 0.02, "{acq:?} {noise:?}: {best}");
        }
    }
}

#[test]
fn replaying_the_observations_gives_the_same_suggestions() {
    let mut opt = BayesOpt::new(branin_space()).random_state(7);
    for _ in 0..14 {
        let x = opt.ask().unwrap();
        assert_eq!(x, opt.ask().unwrap());
        opt.tell(&x, branin(&x)).unwrap();
    }
    let mut replay = BayesOpt::new(branin_space()).random_state(7);
    let (xs, ys) = opt.observations();
    for (x, y) in xs.iter().zip(ys) {
        replay.tell(x, *y).unwrap();
    }
    assert_eq!(replay.ask().unwrap(), opt.ask().unwrap());
    let mut other = BayesOpt::new(branin_space()).random_state(8);
    assert_ne!(
        other.ask().unwrap(),
        BayesOpt::new(branin_space()).random_state(7).ask().unwrap()
    );
}

#[test]
fn handles_constant_and_repeated_observations() {
    let mut opt = BayesOpt::new(vec![Dimension::uniform(0., 1.)]).n_initial_points(3);
    for _ in 0..3 {
        opt.tell(&[0.5], 2.).unwrap();
    }
    for _ in 0..5 {
        let x = opt.ask().unwrap();
        assert!((0. ..=1.).contains(&x[0]));
        opt.tell(&x, 2.).unwrap();
    }
    // Deterministic, same point twice: K is singular without jitter.
    let mut opt = BayesOpt::new(vec![Dimension::uniform(0., 1.)])
        .n_initial_points(2)
        .noise(Noise::Variance(0.));
    opt.tell(&[0.5], 1.).unwrap();
    opt.tell(&[0.5], 1.).unwrap();
    assert_ne!(opt.ask().unwrap(), vec![0.5]);
}

#[test]
fn rejects_bad_settings_and_observations() {
    let dim = Dimension::uniform(0., 1.);
    let bad = [
        BayesOpt::new(vec![]),
        BayesOpt::new(vec![Dimension::uniform(1., 1.)]),
        BayesOpt::new(vec![Dimension::uniform(2., 1.)]),
        BayesOpt::new(vec![Dimension::uniform(0., f64::INFINITY)]),
        BayesOpt::new(vec![Dimension::uniform(f64::NAN, 1.)]),
        BayesOpt::new(vec![Dimension::log_uniform(0., 1.)]),
        BayesOpt::new(vec![dim]).n_initial_points(0),
        BayesOpt::new(vec![dim]).noise(Noise::Variance(-1.)),
        BayesOpt::new(vec![dim]).acquisition(Acquisition::ExpectedImprovement { xi: -1. }),
        BayesOpt::new(vec![dim]).acquisition(Acquisition::LowerConfidenceBound { kappa: f64::NAN }),
    ];
    for mut opt in bad {
        assert!(opt.ask().is_err(), "{opt:?}");
    }
    let mut opt = BayesOpt::new(vec![dim]);
    assert!(opt.best().is_none());
    assert!(opt.tell(&[0.5, 0.5], 0.).is_err());
    assert!(opt.tell(&[1.5], 0.).is_err());
    assert!(opt.tell(&[f64::NAN], 0.).is_err());
    assert!(opt.tell(&[0.5], f64::NAN).is_err());
    assert!(opt.observations().1.is_empty());
}
