use super::*;
use crate::linear_model::testdata::uniform;
use approx::{assert_abs_diff_eq, assert_relative_eq};
use ndarray::array;

/// `per` points around each of `centers` (spread ±0.5).
fn blobs(centers: &[[f64; 2]], per: usize, seed: u64) -> Array2<f64> {
    let mut next = uniform(seed);
    let mut x = Array2::zeros((centers.len() * per, 2));
    for (i, mut row) in x.rows_mut().into_iter().enumerate() {
        let c = centers[i % centers.len()];
        row[0] = c[0] + 0.5 * next();
        row[1] = c[1] + 0.5 * next();
    }
    x
}

#[test]
fn two_clusters_by_hand() {
    let x = array![[0., 0.], [0., 1.], [10., 0.], [10., 1.]];
    let m = KMeans::new(2)
        .init(KMeansInit::Given(array![[1., 0.], [9., 0.]]))
        .fit(x.view())
        .unwrap();
    assert_eq!(m.labels.to_vec(), vec![0, 0, 1, 1]);
    assert_abs_diff_eq!(m.centers, array![[0., 0.5], [10., 0.5]], epsilon = 1e-12);
    assert_abs_diff_eq!(m.inertia, 4. * 0.25, epsilon = 1e-12);
    assert_eq!(m.n_iter, 2); // update, then labels unchanged
    assert_eq!(
        m.predict(array![[1., 1.], [8., 8.]].view())
            .unwrap()
            .to_vec(),
        vec![0, 1]
    );
    let dist = m.transform(array![[0., 0.5]].view()).unwrap();
    assert_abs_diff_eq!(dist, array![[0., 10.]], epsilon = 1e-12);
    assert_abs_diff_eq!(m.score(x.view(), None).unwrap(), -1., epsilon = 1e-12);
}

#[test]
fn weighted_means() {
    let x = array![[0.], [1.], [10.]];
    let w = array![1., 3., 1.];
    let m = KMeans::new(2)
        .init(KMeansInit::Given(array![[0.], [10.]]))
        .fit_weighted(x.view(), Some(w.view()))
        .unwrap();
    assert_abs_diff_eq!(m.centers, array![[0.75], [10.]], epsilon = 1e-12);
    // 1·0.75² + 3·0.25²
    assert_abs_diff_eq!(m.inertia, 0.5625 + 0.1875, epsilon = 1e-12);
}

#[test]
fn empty_cluster_moves_to_the_farthest_point() {
    let x = array![[0.], [1.], [2.], [100.]];
    // Center 1 starts far from everything and gets no points.
    let m = KMeans::new(2)
        .init(KMeansInit::Given(array![[1.], [-1000.]]))
        .fit(x.view())
        .unwrap();
    assert_eq!(m.labels.to_vec(), vec![0, 0, 0, 1]);
    assert_abs_diff_eq!(m.centers, array![[1.], [100.]], epsilon = 1e-12);
}

#[test]
fn kmeans_plus_plus_finds_separated_blobs() {
    let centers = [[0., 0.], [20., 0.], [0., 20.], [20., 20.]];
    let x = blobs(&centers, 50, 1);
    for seed in 0..5 {
        let m = KMeans::new(4).random_state(seed).fit(x.view()).unwrap();
        // Each blob is one cluster: points i and i + 4 share a blob.
        for i in 0..4 {
            assert!(
                (i..200).step_by(4).all(|j| m.labels[j] == m.labels[i]),
                "seed {seed}"
            );
        }
        let distinct: std::collections::HashSet<_> = m.labels.iter().collect();
        assert_eq!(distinct.len(), 4);
    }
    let random = KMeans::new(4)
        .init(KMeansInit::Random)
        .random_state(3)
        .fit(x.view())
        .unwrap();
    assert!(random.inertia < 200. * 0.5); // tight blobs: well under 0.5 per point
}

#[test]
fn deterministic_and_seeded() {
    let x = blobs(&[[0., 0.], [5., 5.], [9., 0.]], 2000, 2);
    let a = KMeans::new(3).random_state(7).fit(x.view()).unwrap();
    let b = KMeans::new(3).random_state(7).fit(x.view()).unwrap();
    assert_eq!(a, b);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let c = pool.install(|| KMeans::new(3).random_state(7).fit(x.view()).unwrap());
    assert_eq!(a, c);
}

#[test]
fn errors() {
    let x = array![[0., 0.], [1., 1.]];
    assert!(KMeans::new(3).fit(x.view()).is_err());
    assert!(KMeans::new(0).fit(x.view()).is_err());
    assert!(KMeans::new(1).fit(array![[f64::NAN]].view()).is_err());
    assert!(
        KMeans::new(2)
            .init(KMeansInit::Given(array![[0.], [1.]]))
            .fit(x.view())
            .is_err()
    );
    assert!(
        KMeans::new(1)
            .n_init(NInit::Count(0))
            .fit(x.view())
            .is_err()
    );
    assert!(
        KMeans::new(2)
            .init(KMeansInit::Random)
            .fit_weighted(x.view(), Some(array![1., 0.].view()))
            .is_err()
    );
    let m = KMeans::new(1).fit(x.view()).unwrap();
    assert!(m.predict(array![[1.]].view()).is_err());
}

/// Distances in single precision, unsure about every second row.
#[derive(Default)]
struct SinglePrecision {
    x: Array2<f32>,
    w: Array1<f64>,
    closest: Array1<f32>,
}

impl SinglePrecision {
    fn to(&self, point: ArrayView1<f64>) -> Array1<f32> {
        let point = point.mapv(|v| v as f32);
        let distance = |x: ArrayView1<f32>| (&x - &point).mapv(|v| v * v).sum();
        Array1::from_iter(self.x.rows().into_iter().map(distance))
    }
}

impl Device for SinglePrecision {
    type Error = KanokError;

    fn load(&mut self, x: ArrayView2<f64>, w: ArrayView1<f64>) -> Result<(), KanokError> {
        self.x = x.mapv(|v| v as f32);
        self.w = w.to_owned();
        Ok(())
    }

    fn clear(&mut self) -> Result<(), KanokError> {
        self.closest = Array1::from_elem(self.x.nrows(), f32::INFINITY);
        Ok(())
    }

    fn potentials(&mut self, points: ArrayView2<f64>) -> Result<Vec<f64>, KanokError> {
        let potential = |p| {
            let d = self.to(p);
            let parts = d.iter().zip(&self.closest).zip(&self.w);
            parts.map(|((a, b), w)| f64::from(a.min(*b)) * w).sum()
        };
        Ok(points.rows().into_iter().map(potential).collect())
    }

    fn add(&mut self, point: ArrayView1<f64>, closest: &mut [f64]) -> Result<(), KanokError> {
        let d = self.to(point);
        self.closest.zip_mut_with(&d, |a, b| *a = a.min(*b));
        for (c, v) in closest.iter_mut().zip(&self.closest) {
            *c = f64::from(*v);
        }
        Ok(())
    }

    fn nearest(&mut self, centers: ArrayView2<f64>, labels: &mut [i32]) -> Result<(), KanokError> {
        let centers = centers.mapv(|v| v as f32);
        for (i, (label, x)) in labels.iter_mut().zip(self.x.rows()).enumerate() {
            let mut best = (f32::INFINITY, -1);
            for (j, c) in centers.rows().into_iter().enumerate() {
                let dist = c.dot(&c) - 2. * x.dot(&c);
                if dist < best.0 {
                    best = (dist, j as i32);
                }
            }
            *label = if i % 2 == 0 { -1 } else { best.1 };
        }
        Ok(())
    }
}

#[test]
fn on_a_device_gives_the_same_fit() {
    let mut rng = Rng::new(5);
    let x = Array2::from_shape_simple_fn((700, 6), || rng.normal() + 3.);
    let mut weights = Array1::from_shape_simple_fn(700, || rng.next_f64());
    weights.slice_mut(s![..40]).fill(0.);
    // Two starting centers far away: their clusters are empty at first.
    let mut init = x.slice(s![..12, ..]).to_owned();
    init.slice_mut(s![..2, ..]).fill(1e3);
    for w in [None, Some(weights.view())] {
        for model in [
            KMeans::new(12)
                .init(KMeansInit::Given(init.clone()))
                .tol(0.),
            KMeans::new(9).random_state(3),
            KMeans::new(5)
                .init(KMeansInit::Random)
                .n_init(NInit::Count(4)),
        ] {
            let cpu = model.fit_weighted(x.view(), w).unwrap();
            let mut device = SinglePrecision::default();
            let other = model.fit_on(x.view(), w, &mut device).unwrap();
            assert_eq!(cpu.labels, other.labels);
            assert_eq!(cpu.n_iter, other.n_iter);
            assert_abs_diff_eq!(cpu.centers, other.centers, epsilon = 1e-10);
            assert_relative_eq!(cpu.inertia, other.inertia, max_relative = 1e-12);
        }
    }
}
