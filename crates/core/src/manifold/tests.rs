use ndarray::{Array2, ArrayView2, array};

use super::tree::student_t;
use super::tsne::{barnes_hut_gradient, conditional, exact_gradient, joint_dense, joint_sparse};
use super::*;
use crate::KanokError;
use crate::neighbors::knn;
use crate::rng::Rng;

/// `per` points around each of `k` well-separated centers.
fn blobs(k: usize, per: usize, d: usize, seed: u64) -> (Array2<f64>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let centers = Array2::from_shape_simple_fn((k, d), || 8. * rng.normal());
    let labels: Vec<usize> = (0..k * per).map(|i| i % k).collect();
    let x = Array2::from_shape_fn((k * per, d), |(i, j)| {
        centers[[labels[i], j]] + rng.normal()
    });
    (x, labels)
}

/// Fraction of points whose nearest neighbor in the map has the same label.
fn neighbor_purity(y: ArrayView2<f64>, labels: &[usize]) -> f64 {
    let nn = knn(y, 1);
    let same = (0..labels.len()).filter(|&i| labels[i] == labels[nn.row(i).0[0] as usize]);
    same.count() as f64 / labels.len() as f64
}

fn random_map(n: usize, k: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..n * k).map(|_| rng.normal()).collect()
}

#[test]
fn conditional_probabilities_have_the_requested_perplexity() {
    let mut rng = Rng::new(0);
    for scale in [1e-6, 1., 1e6] {
        for perplexity in [2., 5., 30.] {
            let d: Vec<f64> = (0..90).map(|_| scale * rng.next_f64()).collect();
            let mut p = vec![0.; d.len()];
            conditional(&d, perplexity, &mut p);
            let entropy: f64 = p.iter().filter(|p| **p > 0.).map(|p| -p * p.ln()).sum();
            assert!(
                (entropy.exp() - perplexity).abs() < 1e-3,
                "{scale} {perplexity}"
            );
            assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
    }
    // A far-away row: exp(-d²) underflows, the probabilities must not.
    let mut p = vec![0.; 3];
    conditional(&[1e8, 1e8 + 1., 1e8 + 2.], 2., &mut p);
    assert!(p.iter().all(|p| p.is_finite()) && p[0] > p[1] && p[1] > p[2]);
    // More exact duplicates than the perplexity: uniform over them.
    conditional(&[0., 0., 0.], 2., &mut p);
    assert!(p.iter().all(|p| (p - 1. / 3.).abs() < 1e-15));
}

#[test]
fn joint_probabilities_are_symmetric_and_sum_to_one() {
    let (x, _) = blobs(3, 20, 4, 1);
    let dense = joint_dense(x.view(), 10., Metric::Euclidean);
    assert!((dense.iter().sum::<f64>() - 1.).abs() < 1e-10);
    for i in 0..60 {
        assert_eq!(dense[i * 60 + i], 0.);
        for j in 0..60 {
            assert_eq!(dense[i * 60 + j], dense[j * 60 + i]);
        }
    }
    // With every other point as a neighbor, the sparse version is the same.
    let sparse = joint_sparse(x.view(), 59, 10., Metric::Euclidean);
    assert!((sparse.values.iter().sum::<f64>() - 1.).abs() < 1e-12);
    for i in 0..60 {
        for e in sparse.starts[i]..sparse.starts[i + 1] {
            let j = sparse.columns[e] as usize;
            assert!((sparse.values[e] - dense[i * 60 + j]).abs() < 1e-12);
        }
    }
}

/// The divergence, written directly from its definition.
fn divergence(p: &[f64], y: &[f64], k: usize, dof: f64) -> f64 {
    let n = y.len() / k;
    let w = |i: usize, j: usize| {
        let d2 = (0..k).map(|a| (y[i * k + a] - y[j * k + a]).powi(2)).sum();
        student_t(d2, dof).1
    };
    let pairs = || (0..n).flat_map(|i| (0..n).filter(move |j| *j != i).map(move |j| (i, j)));
    let z: f64 = pairs().map(|(i, j)| w(i, j)).sum();
    pairs()
        .map(|(i, j)| p[i * n + j] * (p[i * n + j] / (w(i, j) / z)).ln())
        .sum()
}

#[test]
fn exact_gradient_matches_finite_differences() {
    let (x, _) = blobs(2, 12, 5, 2);
    let p = joint_dense(x.view(), 6., Metric::Euclidean);
    for k in [1, 2, 3, 5] {
        let dof = (k as f64 - 1.).max(1.);
        let mut y = random_map(24, k, 3);
        let mut grad = vec![0.; y.len()];
        let kl = exact_gradient(&p, &y, k, dof, &mut grad, true);
        assert!((kl - divergence(&p, &y, k, dof)).abs() < 1e-10);
        for e in 0..y.len() {
            let (h, at) = (1e-5, y[e]);
            y[e] = at + h;
            let up = divergence(&p, &y, k, dof);
            y[e] = at - h;
            let down = divergence(&p, &y, k, dof);
            y[e] = at;
            let numeric = (up - down) / (2. * h);
            assert!(
                (grad[e] - numeric).abs() < 1e-8,
                "k={k}: {} {numeric}",
                grad[e]
            );
        }
    }
}

#[test]
fn barnes_hut_gradient_matches_the_exact_one_at_angle_zero() {
    let (x, _) = blobs(3, 30, 5, 4);
    let sparse = joint_sparse(x.view(), 89, 10., Metric::Euclidean);
    let dense = joint_dense(x.view(), 10., Metric::Euclidean);
    fn compare<const D: usize>(sparse: &super::tsne::Sparse, dense: &[f64], angle: f64) -> f64 {
        let y = random_map(90, D, 5);
        let dof = (D as f64 - 1.).max(1.);
        let (mut a, mut b) = (vec![0.; 90 * D], vec![0.; 90 * D]);
        let ka = barnes_hut_gradient::<D>(sparse, &y, angle, dof, &mut a, true);
        let kb = exact_gradient(dense, &y, D, dof, &mut b, true);
        assert!((ka - kb).abs() < 0.01 + 1e-10);
        let scale = b.iter().fold(0f64, |m, v| m.max(v.abs()));
        a.iter()
            .zip(&b)
            .fold(0f64, |m, (a, b)| m.max((a - b).abs()))
            / scale
    }
    assert!(compare::<1>(&sparse, &dense, 0.) < 1e-9);
    assert!(compare::<2>(&sparse, &dense, 0.) < 1e-9);
    assert!(compare::<3>(&sparse, &dense, 0.) < 1e-9);
    assert!(compare::<2>(&sparse, &dense, 0.5) < 0.05);
    assert!(compare::<3>(&sparse, &dense, 0.5) < 0.05);
}

#[test]
fn separates_clusters_with_every_method_and_init() {
    let (x, labels) = blobs(4, 40, 10, 6);
    for method in [TsneMethod::BarnesHut, TsneMethod::Exact] {
        for init in [TsneInit::Pca, TsneInit::Random] {
            for metric in [Metric::Euclidean, Metric::Cosine] {
                let model = Tsne::new()
                    .perplexity(15.)
                    .method(method)
                    .init(init.clone())
                    .metric(metric)
                    .fit(x.view())
                    .unwrap();
                let purity = neighbor_purity(model.embedding.view(), &labels);
                assert!(purity > 0.98, "{method:?} {init:?} {metric:?}: {purity}");
                assert!(model.kl_divergence > 0. && model.kl_divergence < 1.);
                assert_eq!(model.learning_rate, 50.);
            }
        }
    }
    let map3 = Tsne::new().n_components(3).fit(x.view()).unwrap();
    assert_eq!(map3.embedding.dim(), (160, 3));
    assert!(neighbor_purity(map3.embedding.view(), &labels) > 0.98);
}

#[test]
fn barnes_hut_reaches_the_exact_divergence() {
    let (x, _) = blobs(3, 50, 6, 7);
    let run = |method| {
        Tsne::new()
            .perplexity(20.)
            .method(method)
            .angle(0.2)
            .fit(x.view())
            .unwrap()
            .kl_divergence
    };
    let (bh, exact) = (run(TsneMethod::BarnesHut), run(TsneMethod::Exact));
    assert!((bh - exact).abs() < 0.1, "{bh} {exact}");
}

#[test]
fn reproducible_on_any_number_of_threads() {
    let (x, _) = blobs(3, 120, 6, 8);
    let fit = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| Tsne::new().max_iter(300).fit(x.view()).unwrap())
    };
    assert_eq!(fit(1), fit(7));
    let seeded = |seed| {
        Tsne::new()
            .init(TsneInit::Random)
            .random_state(seed)
            .max_iter(250)
            .fit(x.view())
            .unwrap()
    };
    assert_eq!(seeded(1), seeded(1));
    assert_ne!(seeded(1).embedding, seeded(2).embedding);
}

#[test]
fn small_and_degenerate_inputs() {
    let two = Tsne::new()
        .perplexity(1.)
        .fit(array![[0., 3.], [1., 1.]].view())
        .unwrap();
    assert!(two.embedding.iter().all(|v| v.is_finite()));
    let same = Array2::from_elem((40, 3), 1.);
    let m = Tsne::new().perplexity(5.).fit(same.view()).unwrap();
    assert!(m.embedding.iter().all(|v| v.is_finite()));
    // An explicit start is used as is.
    let start = Array2::from_shape_fn((40, 2), |(i, j)| (i * 2 + j) as f64 * 1e-3);
    let m = Tsne::new()
        .perplexity(5.)
        .init(TsneInit::Array(start))
        .fit(blobs(2, 20, 3, 9).0.view());
    assert!(m.is_ok());
}

#[test]
fn rejects_bad_parameters() {
    let (x, _) = blobs(2, 20, 3, 10);
    let x = x.view();
    let bad = |t: Tsne| {
        assert!(
            matches!(t.fit(x), Err(KanokError::InvalidParameter(_))),
            "{t:?}"
        )
    };
    bad(Tsne::new().n_components(0));
    bad(Tsne::new().n_components(4));
    bad(Tsne::new().perplexity(0.));
    bad(Tsne::new().perplexity(40.));
    bad(Tsne::new().perplexity(f64::NAN));
    bad(Tsne::new().early_exaggeration(0.5));
    bad(Tsne::new().learning_rate(Some(0.)));
    bad(Tsne::new().max_iter(100));
    bad(Tsne::new().angle(1.5));
    bad(Tsne::new().min_grad_norm(-1.));
    let wrong = Tsne::new().init(TsneInit::Array(Array2::zeros((3, 2))));
    assert!(matches!(wrong.fit(x), Err(KanokError::InvalidInput(_))));
    assert!(
        Tsne::new()
            .perplexity(1.)
            .fit(array![[1., f64::NAN], [0., 1.]].view())
            .is_err()
    );
    assert!(Tsne::new().fit(Array2::zeros((1, 3)).view()).is_err());
    let mut zero = x.to_owned();
    zero.row_mut(3).fill(0.);
    let t = Tsne::new()
        .perplexity(5.)
        .metric(Metric::Cosine)
        .fit(zero.view());
    assert!(matches!(t, Err(KanokError::InvalidInput(_))));
}
