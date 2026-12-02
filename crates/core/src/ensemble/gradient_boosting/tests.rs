use super::*;
use crate::linear_model::testdata::uniform;
use crate::tree::DecisionTreeRegressor;
use approx::assert_abs_diff_eq;

fn data(n: usize, d: usize, seed: u64) -> (Array2<f32>, Array1<f64>) {
    let mut next = uniform(seed);
    let x = Array2::from_shape_simple_fn((n, d), || next() as f32);
    let y = x
        .rows()
        .into_iter()
        .map(|r| (3. * f64::from(r[0])).sin() + f64::from(r[1]) * f64::from(r[2]) + 0.1 * next())
        .collect();
    (x, y)
}

#[test]
fn first_stage_is_the_mean_plus_a_shrunken_tree() {
    let (x, y) = data(200, 3, 1);
    let m = GradientBoostingRegressor::new()
        .n_estimators(1)
        .learning_rate(0.5)
        .fit(x.view(), y.view())
        .unwrap();
    let mean = y.mean().unwrap();
    let tree = DecisionTreeRegressor::new()
        .max_depth(Some(3))
        .fit(x.view(), (&y - mean).view())
        .unwrap();
    let expected = tree
        .predict(x.view())
        .unwrap()
        .column(0)
        .mapv(|v| mean + 0.5 * v);
    assert_abs_diff_eq!(
        m.predict(x.view()).unwrap().column(0).to_owned(),
        expected,
        epsilon = 1e-12
    );
    let mse = (&y - &expected).mapv(|v| v * v).mean().unwrap();
    assert_abs_diff_eq!(m.train_score()[0], mse, epsilon = 1e-12);
}

#[test]
fn training_loss_decreases_every_stage() {
    let (x, y) = data(500, 4, 2);
    let reg = GradientBoostingRegressor::new()
        .fit(x.view(), y.view())
        .unwrap();
    assert!(reg.train_score().windows(2).all(|w| w[1] <= w[0]));
    assert_eq!(reg.stages().len(), 100);

    let labels = y.mapv(|v| u32::from(v > 0.));
    let clf = GradientBoostingClassifier::new()
        .fit(x.view(), labels.view())
        .unwrap();
    assert_eq!(clf.loss(), Loss::Binomial);
    assert!(clf.train_score().windows(2).all(|w| w[1] <= w[0] + 1e-12));
    let p = clf.predict(x.view()).unwrap();
    assert_abs_diff_eq!(p.sum_axis(Axis(1)), Array1::ones(500), epsilon = 1e-12);
    let correct = p
        .rows()
        .into_iter()
        .zip(&labels)
        .filter(|(r, l)| u32::from(r[1] > 0.5) == **l)
        .count();
    assert!(correct > 470, "training accuracy {correct}/500");
}

#[test]
fn multiclass_uses_one_tree_per_class() {
    let (x, y) = data(300, 3, 3);
    let labels = y.mapv(|v| u32::from(v > -0.3) + u32::from(v > 0.4));
    let m = GradientBoostingClassifier::new()
        .n_estimators(20)
        .fit(x.view(), labels.view())
        .unwrap();
    assert_eq!(m.loss(), Loss::Multinomial);
    assert!(m.stages().iter().all(|s| s.len() == 3));
    let raw = m.decision_function(x.view()).unwrap();
    assert_eq!(raw.ncols(), 3);
    let p = m.predict(x.view()).unwrap();
    assert_abs_diff_eq!(p.sum_axis(Axis(1)), Array1::ones(300), epsilon = 1e-12);
    let imp = m.feature_importances();
    assert_abs_diff_eq!(imp.sum(), 1., epsilon = 1e-12);
}

#[test]
fn subsample_is_seeded() {
    let (x, y) = data(300, 3, 4);
    let fit = |seed| {
        GradientBoostingRegressor::new()
            .n_estimators(10)
            .subsample(0.5)
            .random_state(seed)
            .fit(x.view(), y.view())
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    assert_ne!(fit(1), fit(2));
    // Each stage's tree saw half the rows.
    assert!(
        fit(1)
            .stages()
            .iter()
            .all(|s| s[0].nodes()[0].n_samples == 150)
    );
}

#[test]
fn errors() {
    let (x, y) = data(50, 3, 5);
    let r = GradientBoostingRegressor::new();
    assert!(r.clone().n_estimators(0).fit(x.view(), y.view()).is_err());
    assert!(r.clone().subsample(0.).fit(x.view(), y.view()).is_err());
    assert!(
        r.clone()
            .learning_rate(-1.)
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(
        r.clone()
            .max_depth(Some(0))
            .fit(x.view(), y.view())
            .is_err()
    );
    let one_class = Array1::<u32>::zeros(50);
    assert!(
        GradientBoostingClassifier::new()
            .fit(x.view(), one_class.view())
            .is_err()
    );
    let m = r.n_estimators(2).fit(x.view(), y.view()).unwrap();
    assert!(m.predict(Array2::zeros((1, 4)).view()).is_err());
}
