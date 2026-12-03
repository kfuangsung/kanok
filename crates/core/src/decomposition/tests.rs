use super::*;
use crate::linear_model::testdata::uniform;
use approx::{assert_abs_diff_eq, assert_relative_eq};
use ndarray::array;

/// `n × d` data with a decaying spectrum: column j scaled by 0.7^j, mixed.
fn data(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut next = uniform(seed);
    let z = Array2::from_shape_fn((n, d), |(_, j)| next() * 0.7f64.powi(j as i32));
    let mix = Array2::from_shape_simple_fn((d, d), &mut next);
    z.dot(&mix) + 5.
}

fn all_solvers() -> [SvdSolver; 3] {
    [
        SvdSolver::Full,
        SvdSolver::CovarianceEigh,
        SvdSolver::Randomized,
    ]
}

#[test]
fn two_dimensional_line_by_hand() {
    // Points on y = x: one component along (1, 1)/√2 explains everything.
    let x = array![[0., 0.], [1., 1.], [2., 2.], [3., 3.]];
    for solver in [SvdSolver::Full, SvdSolver::CovarianceEigh] {
        let m = Pca::default().svd_solver(solver).fit(x.view()).unwrap();
        let r = 1. / 2f64.sqrt();
        assert_abs_diff_eq!(
            m.components.row(0).to_owned(),
            array![r, r],
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(m.explained_variance[0], 10. / 3., epsilon = 1e-12); // Σ 2(t − 1.5)² / 3
        assert_abs_diff_eq!(m.explained_variance_ratio[0], 1., epsilon = 1e-12);
        assert_abs_diff_eq!(m.mean, array![1.5, 1.5], epsilon = 1e-15);
    }
}

#[test]
fn solvers_agree_and_components_are_orthonormal() {
    let x = data(400, 8, 1);
    let full = Pca::new(NComponents::Count(4))
        .svd_solver(SvdSolver::Full)
        .fit(x.view())
        .unwrap();
    for solver in all_solvers() {
        let m = Pca::new(NComponents::Count(4))
            .svd_solver(solver)
            .fit(x.view())
            .unwrap();
        assert_abs_diff_eq!(m.components, full.components, epsilon = 1e-8);
        assert_abs_diff_eq!(
            m.explained_variance,
            full.explained_variance,
            epsilon = 1e-10
        );
        let gram = m.components.dot(&m.components.t());
        assert_abs_diff_eq!(gram, Array2::eye(4), epsilon = 1e-10);
    }
}

#[test]
fn keeping_everything_reconstructs_exactly() {
    for (n, d) in [(50, 6), (6, 20)] {
        let x = data(n, d, 2);
        let m = Pca::default()
            .svd_solver(SvdSolver::Full)
            .fit(x.view())
            .unwrap();
        assert_eq!(m.n_components(), n.min(d));
        let back = m
            .inverse_transform(m.transform(x.view()).unwrap().view())
            .unwrap();
        assert_abs_diff_eq!(back, x, epsilon = 1e-9);
        let w = Pca::default().whiten(true).fit(x.view()).unwrap();
        let z = w.transform(x.view()).unwrap();
        // Whitened scores have unit variance per component.
        let var = z.var_axis(Axis(0), 1.);
        assert_abs_diff_eq!(
            var.slice(ndarray::s![..3]).to_owned(),
            Array1::ones(3),
            epsilon = 1e-8
        );
        assert_abs_diff_eq!(w.inverse_transform(z.view()).unwrap(), x, epsilon = 1e-9);
    }
}

#[test]
fn variance_ratio_and_auto_solver() {
    let x = data(300, 10, 3);
    let m = Pca::new(NComponents::VarianceRatio(0.9))
        .fit(x.view())
        .unwrap();
    let full = Pca::default().fit(x.view()).unwrap();
    let mut acc = 0.;
    let k = full
        .explained_variance_ratio
        .iter()
        .take_while(|&&r| {
            acc += r;
            acc <= 0.9
        })
        .count()
        + 1;
    assert_eq!(m.n_components(), k);
    assert!(m.explained_variance_ratio.sum() > 0.9);
    let p = Pca::default();
    assert_eq!(p.resolve_solver(1000, 50), SvdSolver::CovarianceEigh);
    assert_eq!(p.resolve_solver(100, 300), SvdSolver::Full);
    assert_eq!(
        Pca::new(NComponents::Count(10)).resolve_solver(600, 2000),
        SvdSolver::Randomized
    );
    assert_eq!(p.resolve_solver(600, 2000), SvdSolver::Full);
}

#[test]
fn errors() {
    let x = data(20, 4, 4);
    assert!(Pca::new(NComponents::Count(5)).fit(x.view()).is_err());
    assert!(Pca::new(NComponents::Count(0)).fit(x.view()).is_err());
    assert!(
        Pca::new(NComponents::VarianceRatio(1.5))
            .fit(x.view())
            .is_err()
    );
    assert!(Pca::default().fit(array![[1., 2.]].view()).is_err());
    let m = Pca::default().fit(x.view()).unwrap();
    assert!(m.transform(array![[1.]].view()).is_err());
}

/// Matrix products in single precision.
#[derive(Default)]
struct SinglePrecision {
    x: Array2<f32>,
    y: Array2<f32>,
}

impl Device for SinglePrecision {
    type Error = KanokError;

    fn load(&mut self, x: ArrayView2<f64>) -> Result<(), KanokError> {
        self.x = x.mapv(|v| v as f32);
        Ok(())
    }

    fn multiply(&mut self, z: ArrayView2<f64>) -> Result<(), KanokError> {
        self.y = self.x.dot(&z.mapv(|v| v as f32));
        Ok(())
    }

    fn gram(&mut self) -> Result<Array2<f64>, KanokError> {
        Ok(self.y.t().dot(&self.y).mapv(f64::from))
    }

    fn rotate(&mut self, t: ArrayView2<f64>) -> Result<(), KanokError> {
        self.y = self.y.dot(&t.mapv(|v| v as f32));
        Ok(())
    }

    fn back(&mut self) -> Result<Array2<f64>, KanokError> {
        Ok(self.x.t().dot(&self.y).mapv(f64::from))
    }
}

#[test]
fn on_a_device_matches_the_exact_solver() {
    let mut rng = Rng::new(7);
    for (n, d) in [(400, 60), (60, 400)] {
        // Scales from 1 down to 1e-5: more than one pass of the Gram matrix resolves.
        let scale = |j: usize| 10f64.powf(-5. * j as f64 / d as f64);
        let x = Array2::from_shape_fn((n, d), |(_, j)| 4. + rng.normal() * scale(j));
        let exact = Pca::new(NComponents::Count(8))
            .svd_solver(SvdSolver::Full)
            .fit(x.view())
            .unwrap();
        let got = Pca::new(NComponents::Count(8))
            .fit_on(x.view(), &mut SinglePrecision::default())
            .unwrap();
        for (a, b) in exact.singular_values.iter().zip(&got.singular_values) {
            assert_relative_eq!(a, b, max_relative = 1e-4);
        }
        for (a, b) in exact
            .components
            .rows()
            .into_iter()
            .zip(got.components.rows())
        {
            assert!(a.dot(&b) > 0.999, "{}", a.dot(&b));
        }
        let ratio = exact.explained_variance_ratio.sum();
        assert_relative_eq!(
            ratio,
            got.explained_variance_ratio.sum(),
            max_relative = 1e-4
        );
    }
    // Constant and rank-one data.
    let rank1 = Array2::from_shape_fn((50, 8), |(i, _)| i as f64);
    let got = Pca::new(NComponents::Count(2))
        .fit_on(rank1.view(), &mut SinglePrecision::default())
        .unwrap();
    assert_relative_eq!(got.explained_variance_ratio[0], 1., max_relative = 1e-5);
    let constant = Array2::from_elem((50, 8), 3.);
    Pca::new(NComponents::Count(2))
        .fit_on(constant.view(), &mut SinglePrecision::default())
        .unwrap();
}
