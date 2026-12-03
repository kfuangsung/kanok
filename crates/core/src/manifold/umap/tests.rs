use ndarray::{Array2, ArrayView2, array, s};

use super::spectral::{components, eigenvectors};
use super::*;

fn blobs(k: usize, per: usize, d: usize, spread: f64, seed: u64) -> (Array2<f64>, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let centers = Array2::from_shape_simple_fn((k, d), || spread * rng.normal());
    let labels: Vec<usize> = (0..k * per).map(|i| i % k).collect();
    let x = Array2::from_shape_fn((k * per, d), |(i, j)| {
        centers[[labels[i], j]] + rng.normal()
    });
    (x, labels)
}

/// Fraction of rows of `y` whose nearest row of `map` has their label.
fn purity(y: ArrayView2<f32>, labels: &[usize]) -> f64 {
    let nn = knn(y.mapv(f64::from).view(), 1);
    let same = (0..labels.len()).filter(|&i| labels[i] == labels[nn.row(i).0[0] as usize]);
    same.count() as f64 / labels.len() as f64
}

fn exact_neighbors(x: &Array2<f64>, k: usize) -> NeighborTable {
    let nn = knn(x.view(), k);
    let found: Vec<(u32, f64)> = nn.indices.into_iter().zip(nn.sq_dists).collect();
    Umap::new().neighbors(&found, k)
}

fn ring(n: usize) -> Sparse {
    Sparse::from_rows((0..n).map(|i| {
        let mut row = vec![(((i + 1) % n) as u32, 1.), (((i + n - 1) % n) as u32, 1.)];
        row.sort_by_key(|e| e.0);
        row
    }))
}

#[test]
fn curve_matches_scipy() {
    // scipy.optimize.curve_fit, as in umap-learn's find_ab_params.
    for (spread, min_dist, a, b) in REFERENCE_CURVES {
        let (ours_a, ours_b) = curve(spread, min_dist);
        assert!(
            (ours_a - a).abs() < 1e-5 * a,
            "{spread} {min_dist}: {ours_a} {a}"
        );
        assert!(
            (ours_b - b).abs() < 1e-5 * b,
            "{spread} {min_dist}: {ours_b} {b}"
        );
    }
}

#[test]
fn bandwidths_give_the_target_sum() {
    let (x, _) = blobs(3, 30, 5, 4., 1);
    let nn = exact_neighbors(&x, 14);
    let (sigmas, rhos) = smooth_distances(&nn, true);
    for (i, d) in nn.dists.chunks(15).enumerate() {
        assert_eq!(rhos[i], d[1]);
        let sum: f64 = d[1..]
            .iter()
            .map(|d| membership(*d, sigmas[i], rhos[i]))
            .sum();
        assert!((sum - 15f64.log2()).abs() < 1e-4);
    }
}

#[test]
fn graph_is_symmetric_with_unit_nearest_neighbors() {
    let (x, _) = blobs(3, 40, 5, 4., 2);
    let m = Umap::new().n_epochs(Some(0)).fit(x.view()).unwrap();
    let get = |i: usize, j: usize| m.graph.row(i).find(|e| e.0 == j).map(|e| e.1);
    for i in 0..120 {
        assert!(m.graph.row(i).any(|e| e.1 > 1. - 1e-12), "row {i}");
        for (j, w) in m.graph.row(i) {
            assert!(i != j && w > 0. && w <= 1.);
            assert!((get(j, i).unwrap() - w).abs() < 1e-12);
        }
    }
}

#[test]
fn eigenvectors_of_known_graphs() {
    // A ring's normalized adjacency has eigenvalues cos(2πk/n), each twice.
    for n in [12, 50, 400] {
        let v = eigenvectors(&ring(n), 2, &mut Rng::new(0));
        let want = (2. * std::f64::consts::PI / n as f64).cos();
        for c in 0..2 {
            let col = v.column(c);
            assert!((col.dot(&col) - 1.).abs() < 1e-8);
            assert!(col.sum().abs() < 1e-6);
            let image: Vec<f64> = (0..n)
                .map(|i| (col[(i + 1) % n] + col[(i + n - 1) % n]) / 2.)
                .collect();
            let value: f64 = image.iter().zip(col).map(|(a, b)| a * b).sum();
            assert!((value - want).abs() < 1e-6, "n={n} {value} {want}");
            let residual: f64 = image
                .iter()
                .zip(col)
                .map(|(a, b)| (a - value * b).powi(2))
                .sum();
            assert!(residual.sqrt() < 2e-4, "n={n} {residual}");
        }
        assert!(v.column(0).dot(&v.column(1)).abs() < 1e-8);
    }
}

#[test]
fn connected_components() {
    let g = Sparse::from_rows([vec![(2, 1.)], vec![], vec![(0, 1.), (3, 1.)], vec![(2, 1.)]]);
    assert_eq!(components(&g), (2, vec![0, 1, 0, 0]));
    assert_eq!(components(&ring(9)).0, 1);
}

#[test]
fn separates_clusters_with_every_init() {
    let (x, labels) = blobs(4, 60, 10, 6., 3);
    let custom = UmapInit::Array(x.slice(s![.., ..2]).to_owned());
    for init in [UmapInit::Spectral, UmapInit::Pca, UmapInit::Random, custom] {
        for (metric, dim) in [
            (Metric::Euclidean, 2),
            (Metric::Cosine, 2),
            (Metric::Euclidean, 5),
        ] {
            let init = match &init {
                UmapInit::Array(_) if dim != 2 => continue,
                init => init.clone(),
            };
            let umap = Umap::new().init(init).metric(metric).n_components(dim);
            let m = umap.fit(x.view()).unwrap();
            assert_eq!(m.embedding.dim(), (240, dim));
            let p = purity(m.embedding.view(), &labels);
            assert!(p > 0.98, "{umap:?}: {p}");
        }
    }
    let m = Umap::new().reproducible(false).fit(x.view()).unwrap();
    assert!(purity(m.embedding.view(), &labels) > 0.98);
}

#[test]
fn same_seed_same_map_on_any_number_of_threads() {
    let (x, _) = blobs(3, 60, 6, 4., 4);
    let fit = |threads, seed| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                Umap::new()
                    .random_state(seed)
                    .fit(x.view())
                    .unwrap()
                    .embedding
            })
    };
    assert_eq!(fit(1, 7), fit(6, 7));
    assert_ne!(fit(6, 7), fit(6, 8));
}

#[test]
fn transform_puts_new_rows_with_their_cluster() {
    let (all, labels) = blobs(4, 80, 8, 6., 5);
    let (train, test) = (all.slice(s![..240, ..]), all.slice(s![240.., ..]));
    for metric in [Metric::Euclidean, Metric::Cosine] {
        let m = Umap::new().metric(metric).fit(train).unwrap();
        let y = m.transform(test).unwrap();
        assert_eq!(y.dim(), (80, 2));
        let nn = knn_query(
            y.mapv(f64::from).view(),
            m.embedding.mapv(f64::from).view(),
            1,
        );
        let right = (0..80).filter(|&i| labels[nn.indices[i] as usize] == labels[240 + i]);
        assert!(right.count() >= 78);
        assert_eq!(m.transform(test).unwrap(), y);
    }
    let m = Umap::new().fit(train).unwrap();
    assert_eq!(m.transform(test.slice(s![..0, ..])).unwrap().dim(), (0, 2));
    assert!(m.transform(test.slice(s![.., ..3])).is_err());
}

#[test]
fn index_neighbors_give_a_similar_graph() {
    let (x, _) = blobs(5, 300, 8, 4., 6);
    let umap = Umap::new();
    let index = build_index(&x, 15, 1).unwrap();
    let exact = exact_neighbors(&x, 14);
    let found = approximate(&index, x.view(), &x, 14, true).unwrap();
    let approx = umap.neighbors(&found, 14);
    let hits = exact
        .indices
        .chunks(15)
        .zip(approx.indices.chunks(15))
        .map(|(e, a)| e.iter().filter(|i| a.contains(i)).count())
        .sum::<usize>();
    assert!(hits as f64 >= 0.98 * exact.indices.len() as f64);
    for (i, row) in approx.indices.chunks(15).enumerate() {
        assert_eq!(row[0] as usize, i);
        assert!(row[1..].iter().all(|&j| j as usize != i));
    }
}

#[test]
fn disconnected_duplicate_and_tiny_inputs() {
    // Far-apart groups: more components than 2 * n_components, and fewer.
    for k in [3, 7] {
        let (x, labels) = blobs(k, 25, 4, 1e4, 7);
        let m = Umap::new().n_neighbors(5).fit(x.view()).unwrap();
        assert!(components(&m.graph).0 >= k);
        assert!(purity(m.embedding.view(), &labels) > 0.98, "{k}");
    }
    let same = Array2::from_elem((30, 3), 2.);
    for init in [UmapInit::Spectral, UmapInit::Random] {
        let m = Umap::new().init(init).fit(same.view()).unwrap();
        assert!(m.embedding.iter().all(|v| v.is_finite()));
    }
    for n in 3..8 {
        let (x, _) = blobs(1, n, 3, 1., n as u64);
        let m = Umap::new().fit(x.view()).unwrap();
        assert_eq!(m.n_neighbors, n - 1);
        assert_eq!(m.transform(x.view()).unwrap().nrows(), n);
    }
}

#[test]
fn rejects_bad_parameters() {
    let (x, _) = blobs(2, 20, 3, 4., 8);
    let x = x.view();
    let bad = |u: Umap| {
        assert!(
            matches!(u.fit(x), Err(KanokError::InvalidParameter(_))),
            "{u:?}"
        )
    };
    bad(Umap::new().n_neighbors(1));
    bad(Umap::new().n_components(0));
    bad(Umap::new().learning_rate(0.));
    bad(Umap::new().learning_rate(f64::NAN));
    bad(Umap::new().spread(0.));
    bad(Umap::new().min_dist(2.));
    bad(Umap::new().min_dist(-0.1));
    let wrong = Umap::new().init(UmapInit::Array(Array2::zeros((3, 2))));
    assert!(matches!(wrong.fit(x), Err(KanokError::InvalidInput(_))));
    assert!(Umap::new().fit(array![[1.], [2.]].view()).is_err());
    assert!(
        Umap::new()
            .fit(array![[1.], [2.], [f64::NAN]].view())
            .is_err()
    );
    let mut zero = x.to_owned();
    zero.row_mut(0).fill(0.);
    assert!(Umap::new().metric(Metric::Cosine).fit(zero.view()).is_err());
}

/// (spread, min_dist, a, b)
const REFERENCE_CURVES: [(f64, f64, f64, f64); 6] = [
    (1.0, 0.1, 1.57694346046584, 0.8950608779639974),
    (1.0, 0.0, 1.9328083980052901, 0.7904949736958765),
    (1.0, 0.5, 0.5830300203968329, 1.3341669926352966),
    (1.0, 0.99, 0.11930530009434795, 1.9163904156842868),
    (2.0, 0.1, 0.5446605405999497, 0.8420554262505799),
    (0.5, 0.25, 3.7062902060178198, 1.3341672477627904),
];

#[test]
fn given_neighbors_give_the_same_map() {
    let (x, _) = blobs(4, 60, 5, 8., 21);
    for metric in [Metric::Euclidean, Metric::Cosine] {
        let model = Umap::new()
            .metric(metric)
            .n_neighbors(10)
            .n_epochs(Some(30));
        let expected = model.fit(x.view()).unwrap();
        let data = match metric {
            Metric::Euclidean => x.clone(),
            Metric::Cosine => unit_rows(x.view()).unwrap(),
        };
        // The row itself, more neighbors than needed, and not in order.
        let nn = knn_query(data.view(), data.view(), 14);
        let ids = Array2::from_shape_fn((x.nrows(), 14), |(i, j)| nn.row(i).0[13 - j]);
        let got = model.fit_with_neighbors(x.view(), ids.view()).unwrap();
        assert_eq!(expected.embedding, got.embedding);
        assert_eq!(expected.rhos, got.rhos);
    }
    let model = Umap::new().n_neighbors(4);
    let x = x.slice(s![..6, ..]);
    let bad = |ids: Array2<u32>| {
        let result = model.fit_with_neighbors(x, ids.view());
        assert!(matches!(result, Err(KanokError::InvalidInput(_))));
    };
    bad(Array2::zeros((5, 3)));
    bad(Array2::from_elem((6, 3), 6));
    bad(Array2::from_elem((6, 5), 1)); // the same one again and again
    bad(Array2::zeros((6, 0)));
}
