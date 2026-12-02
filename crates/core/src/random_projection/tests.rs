use super::*;
use crate::linear_model::testdata::uniform;
use approx::assert_abs_diff_eq;

fn data(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut next = uniform(seed);
    Array2::from_shape_simple_fn((n, d), &mut next)
}

#[test]
fn jl_bound_matches_the_formula() {
    // scikit-learn: johnson_lindenstrauss_min_dim(1e6, eps=0.5) == 663
    assert_eq!(johnson_lindenstrauss_min_dim(1_000_000, 0.5).unwrap(), 663);
    assert_eq!(johnson_lindenstrauss_min_dim(1000, 0.1).unwrap(), 5920);
    assert!(johnson_lindenstrauss_min_dim(10, 1.).is_err());
    assert!(johnson_lindenstrauss_min_dim(0, 0.5).is_err());
    let x = data(100, 50, 1);
    // Auto needs 3947 > 50 dimensions: refused, like scikit-learn.
    assert!(GaussianRandomProjection::default().fit(x.view()).is_err());
}

#[test]
fn gaussian_entries_have_variance_one_over_k() {
    let x = data(10, 2000, 2);
    let p = GaussianRandomProjection::new(ProjectionDim::Count(100))
        .random_state(3)
        .fit(x.view())
        .unwrap();
    let c = &p.components;
    assert_eq!(c.dim(), (100, 2000));
    assert!(c.mean().unwrap().abs() < 0.002);
    assert_abs_diff_eq!(c.var(0.), 1. / 100., epsilon = 2e-4);
    assert_abs_diff_eq!(
        p.transform(x.view()).unwrap(),
        x.dot(&c.t()),
        epsilon = 1e-12
    );
}

#[test]
fn sparse_entries_follow_the_density() {
    let x = data(10, 10_000, 4);
    let p = SparseRandomProjection::new(ProjectionDim::Count(200))
        .random_state(5)
        .fit(x.view())
        .unwrap();
    assert_abs_diff_eq!(p.density, 0.01, epsilon = 1e-15);
    let nnz = p.data.len() as f64;
    assert!((nnz / (200. * 10_000.) - 0.01).abs() < 0.0005, "{nnz}");
    let v = (100f64).sqrt() / (200f64).sqrt();
    assert!(p.data.iter().all(|&a| (a.abs() - v).abs() < 1e-12));
    let positive = p.data.iter().filter(|&&a| a > 0.).count() as f64;
    assert!((positive / nnz - 0.5).abs() < 0.02);
    // Columns within a row are distinct and sorted.
    for r in 0..200 {
        let cols = &p.indices[p.indptr[r]..p.indptr[r + 1]];
        assert!(cols.windows(2).all(|w| w[0] < w[1]));
    }
    assert_abs_diff_eq!(
        p.transform(x.view()).unwrap(),
        x.dot(&p.to_dense().t()),
        epsilon = 1e-10
    );
    let full = SparseRandomProjection::new(ProjectionDim::Count(4))
        .density(Density::Value(1.))
        .fit(x.view())
        .unwrap();
    assert_eq!(full.data.len(), 4 * 10_000);
}

#[test]
fn distances_are_preserved() {
    let x = data(200, 5000, 6);
    let eps = 0.3;
    let k = johnson_lindenstrauss_min_dim(200, eps).unwrap();
    for z in [
        GaussianRandomProjection::new(ProjectionDim::Auto { eps })
            .fit(x.view())
            .unwrap()
            .transform(x.view())
            .unwrap(),
        SparseRandomProjection::new(ProjectionDim::Auto { eps })
            .fit(x.view())
            .unwrap()
            .transform(x.view())
            .unwrap(),
    ] {
        assert_eq!(z.ncols(), k);
        let mut ok = 0;
        let mut total = 0;
        for i in 0..200 {
            for j in i + 1..200 {
                let d0: f64 = (&x.row(i) - &x.row(j)).mapv(|v| v * v).sum();
                let d1: f64 = (&z.row(i) - &z.row(j)).mapv(|v| v * v).sum();
                total += 1;
                ok += usize::from((d1 / d0 - 1.).abs() < eps);
            }
        }
        assert!(ok as f64 / total as f64 > 0.99, "{ok}/{total}");
    }
}

#[test]
fn seeded_and_errors() {
    let x = data(5, 300, 7);
    let fit = |s| {
        SparseRandomProjection::new(ProjectionDim::Count(20))
            .random_state(s)
            .fit(x.view())
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    assert_ne!(fit(1), fit(2));
    let sp = SparseRandomProjection::new(ProjectionDim::Count(5));
    assert!(
        sp.clone()
            .density(Density::Value(0.))
            .fit(x.view())
            .is_err()
    );
    assert!(
        SparseRandomProjection::new(ProjectionDim::Count(0))
            .fit(x.view())
            .is_err()
    );
    let p = sp.fit(x.view()).unwrap();
    assert!(p.transform(data(2, 3, 8).view()).is_err());
}
