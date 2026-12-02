use super::*;
use crate::linear_model::testdata::uniform;
use crate::tree::{DecisionTreeClassifier, DecisionTreeRegressor};
use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2};

fn data(n: usize, d: usize, seed: u64) -> (Array2<f32>, Array1<f64>) {
    let mut next = uniform(seed);
    let x = Array2::from_shape_simple_fn((n, d), || next() as f32);
    let y = x
        .rows()
        .into_iter()
        .map(|r| (3. * f64::from(r[0])).sin() + f64::from(r[1]) + 0.3 * next())
        .collect();
    (x, y)
}

fn r2(y: &Array1<f64>, p: &Array1<f64>) -> f64 {
    let mean = y.mean().unwrap();
    1. - (y - p).mapv(|v| v * v).sum() / y.mapv(|v| (v - mean).powi(2)).sum()
}

#[test]
fn without_bootstrap_or_feature_sampling_every_tree_is_the_plain_tree() {
    let (x, y) = data(300, 4, 1);
    let forest = RandomForestRegressor::new()
        .n_estimators(5)
        .bootstrap(false)
        .max_depth(Some(6))
        .fit(x.view(), y.view())
        .unwrap();
    let tree = DecisionTreeRegressor::new()
        .max_depth(Some(6))
        .fit(x.view(), y.view())
        .unwrap();
    assert!(forest.trees().iter().all(|t| t == &tree));
    assert_abs_diff_eq!(
        forest.predict(x.view()).unwrap(),
        tree.predict(x.view()).unwrap(),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(
        forest.feature_importances(),
        tree.feature_importances(),
        epsilon = 1e-12
    );
}

#[test]
fn averaging_beats_a_single_tree_out_of_sample() {
    let (x, y) = data(1500, 6, 2);
    let (xt, yt) = data(1000, 6, 3);
    let forest = RandomForestRegressor::new()
        .n_estimators(50)
        .random_state(7)
        .fit(x.view(), y.view())
        .unwrap();
    let tree = DecisionTreeRegressor::new()
        .fit(x.view(), y.view())
        .unwrap();
    let rf = r2(
        &yt,
        &forest.predict(xt.view()).unwrap().column(0).to_owned(),
    );
    let dt = r2(&yt, &tree.predict(xt.view()).unwrap().column(0).to_owned());
    assert!(rf > dt + 0.02, "forest {rf} vs tree {dt}");
    let imp = forest.feature_importances();
    assert_abs_diff_eq!(imp.sum(), 1., epsilon = 1e-12);
    assert!(imp[0] > 0.3 && imp[1] > 0.2, "{imp}"); // the informative features
}

#[test]
fn seeded_and_classifier_probabilities() {
    let (x, y) = data(400, 5, 4);
    let labels = y.mapv(|v| u32::from(v > 0.) + u32::from(v > 1.));
    let fit = |seed| {
        RandomForestClassifier::new()
            .n_estimators(20)
            .random_state(seed)
            .fit(x.view(), labels.view())
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    assert_ne!(fit(1), fit(2));
    let p = fit(1).predict(x.view()).unwrap();
    assert_eq!(p.ncols(), 3);
    assert_abs_diff_eq!(p.sum_axis(Axis(1)), Array1::ones(400), epsilon = 1e-12);
    let correct = fit(1)
        .predict_class(x.view())
        .unwrap()
        .iter()
        .zip(&labels)
        .filter(|(a, b)| **a == **b as usize)
        .count();
    assert!(correct > 390, "training accuracy {correct}/400");
    // One tree on all rows with all features is the plain decision tree.
    let one = RandomForestClassifier::new()
        .n_estimators(1)
        .bootstrap(false)
        .max_features(MaxFeatures::All)
        .fit(x.view(), labels.view())
        .unwrap();
    let tree = DecisionTreeClassifier::new()
        .fit(x.view(), labels.view())
        .unwrap();
    assert_eq!(one.trees()[0], tree);
}

#[test]
fn bootstrap_counts_follow_weights() {
    let mut rng = Rng::new(3);
    let c = bootstrap_counts(&mut rng, 4, 10_000, None);
    assert_eq!(c.iter().sum::<f64>(), 10_000.);
    assert!(c.iter().all(|&v| (2300. ..2700.).contains(&v)), "{c:?}");
    let cum = [1., 1., 4., 4.]; // weights 1, 0, 3, 0
    let c = bootstrap_counts(&mut rng, 4, 10_000, Some(&cum));
    assert_eq!((c[1], c[3]), (0., 0.));
    assert!((2300. ..2700.).contains(&c[0]), "{c:?}");
}

#[test]
fn max_samples_and_errors() {
    let (x, y) = data(100, 3, 5);
    let small = RandomForestRegressor::new()
        .n_estimators(3)
        .max_samples(Some(MaxSamples::Count(10)))
        .fit(x.view(), y.view())
        .unwrap();
    assert!(
        small
            .trees()
            .iter()
            .all(|t| t.nodes()[0].weighted_n_samples == 10.)
    );
    let half = RandomForestRegressor::new()
        .n_estimators(2)
        .max_samples(Some(MaxSamples::Fraction(0.5)))
        .fit(x.view(), y.view())
        .unwrap();
    assert!(
        half.trees()
            .iter()
            .all(|t| t.nodes()[0].weighted_n_samples == 50.)
    );

    let r = RandomForestRegressor::new();
    assert!(r.clone().n_estimators(0).fit(x.view(), y.view()).is_err());
    assert!(
        r.clone()
            .bootstrap(false)
            .max_samples(Some(MaxSamples::Count(5)))
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(
        r.clone()
            .max_samples(Some(MaxSamples::Fraction(1.5)))
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(
        r.clone()
            .min_samples_leaf(0)
            .fit(x.view(), y.view())
            .is_err()
    );
    let f = r.n_estimators(2).fit(x.view(), y.view()).unwrap();
    assert!(f.predict(Array2::zeros((2, 7)).view()).is_err());
}
