use super::*;
use crate::linear_model::testdata::uniform;
use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, array, s};

/// `n × d` uniform features and a nonlinear target.
fn data(n: usize, d: usize, seed: u64) -> (Array2<f32>, Array1<f64>) {
    let mut next = uniform(seed);
    let x = Array2::from_shape_simple_fn((n, d), || next() as f32);
    let y = x
        .rows()
        .into_iter()
        .map(|r| {
            let r = r.mapv(f64::from);
            (3. * r[0]).sin() + r[1] * r[1 % d] - 0.5 * r[d - 1] + 0.1 * next()
        })
        .collect();
    (x, y)
}

fn classes(y: &Array1<f64>) -> Array1<u32> {
    y.mapv(|v| {
        if v < -0.3 {
            0
        } else if v < 0.4 {
            1
        } else {
            2
        }
    })
}

#[test]
fn one_split_by_hand() {
    let x = array![[1f32], [2.], [3.], [4.]];
    let y = array![0u32, 0, 1, 1];
    let t = DecisionTreeClassifier::new()
        .fit(x.view(), y.view())
        .unwrap();
    assert_eq!(t.node_count(), 3);
    let root = &t.nodes()[0];
    assert_eq!(
        (root.children, root.feature, root.threshold),
        (Some((1, 2)), 0, 2.5)
    );
    assert_eq!(root.impurity, 0.5);
    assert_eq!(t.values().row(1).to_vec(), vec![1., 0.]);
    assert_eq!(t.values().row(2).to_vec(), vec![0., 1.]);
    assert_eq!(t.depth(), 1);
    assert_eq!(t.n_leaves(), 2);
    let new = array![[0f32], [2.5], [2.6]];
    assert_eq!(t.predict_class(new.view()).unwrap().to_vec(), vec![0, 0, 1]);
    assert_eq!(t.apply(new.view()).unwrap().to_vec(), vec![1, 1, 2]);
}

#[test]
fn regression_leaves_hold_means() {
    let x = array![[0f32], [1.], [2.], [10.], [11.]];
    let y = array![1., 2., 3., 10., 12.];
    let t = DecisionTreeRegressor::new()
        .max_depth(Some(1))
        .fit(x.view(), y.view())
        .unwrap();
    assert_eq!(t.nodes()[0].threshold, 6.);
    assert_abs_diff_eq!(t.values()[[1, 0]], 2.);
    assert_abs_diff_eq!(t.values()[[2, 0]], 11.);
    assert_abs_diff_eq!(t.values()[[0, 0]], 28. / 5.);
}

#[test]
fn full_depth_fits_training_data_and_skips_constant_features() {
    let (mut x, y) = data(300, 4, 1);
    x.column_mut(2).fill(7.); // constant: must never be split on
    let t = DecisionTreeRegressor::new()
        .fit(x.view(), y.view())
        .unwrap();
    let pred = t.predict(x.view()).unwrap();
    assert_abs_diff_eq!(pred.column(0).to_owned(), y, epsilon = 1e-12);
    assert!(
        t.nodes()
            .iter()
            .all(|n| n.children.is_none() || n.feature != 2)
    );
    let imp = t.feature_importances();
    assert_abs_diff_eq!(imp.sum(), 1., epsilon = 1e-12);
    assert_eq!(imp[2], 0.);
}

#[test]
fn stopping_rules() {
    let (x, y) = data(400, 3, 2);
    let t = DecisionTreeRegressor::new()
        .max_depth(Some(3))
        .min_samples_leaf(20)
        .fit(x.view(), y.view())
        .unwrap();
    assert!(t.depth() <= 3);
    assert!(
        t.nodes()
            .iter()
            .filter(|n| n.children.is_none())
            .all(|n| n.n_samples >= 20)
    );

    // Every split must decrease impurity by at least min_impurity_decrease.
    let t = DecisionTreeRegressor::new()
        .min_impurity_decrease(0.01)
        .fit(x.view(), y.view())
        .unwrap();
    let total = t.nodes()[0].weighted_n_samples;
    for n in t.nodes() {
        if let Some((l, r)) = n.children {
            let (l, r) = (&t.nodes()[l], &t.nodes()[r]);
            let dec = (n.weighted_n_samples * n.impurity
                - l.weighted_n_samples * l.impurity
                - r.weighted_n_samples * r.impurity)
                / total;
            assert!(dec + f64::EPSILON >= 0.01);
        }
    }
    let stump = DecisionTreeRegressor::new()
        .min_impurity_decrease(1e9)
        .fit(x.view(), y.view())
        .unwrap();
    assert_eq!(stump.node_count(), 1);
    assert_eq!(stump.feature_importances(), Array1::<f64>::zeros(3));
}

#[test]
fn integer_weights_equal_duplicated_rows() {
    let (x, y) = data(60, 3, 3);
    let y = classes(&y);
    let w = Array1::from_shape_fn(60, |i| (i % 3) as f64); // 0, 1 or 2 copies
    let mut rows = Vec::new();
    for i in 0..60 {
        for _ in 0..(i % 3) {
            rows.push(i);
        }
    }
    let xd = x.select(ndarray::Axis(0), &rows);
    let yd = y.select(ndarray::Axis(0), &rows);
    let model = DecisionTreeClassifier::new().max_depth(Some(4));
    let a = model
        .fit_weighted(x.view(), y.view(), Some(w.view()))
        .unwrap();
    let b = model.fit(xd.view(), yd.view()).unwrap();
    assert_eq!(a.node_count(), b.node_count());
    for (na, nb) in a.nodes().iter().zip(b.nodes()) {
        assert_eq!((na.children, na.feature), (nb.children, nb.feature));
        assert!(na.threshold == nb.threshold || na.children.is_none());
        assert_abs_diff_eq!(na.weighted_n_samples, nb.n_samples as f64);
    }
    assert_abs_diff_eq!(a.values(), b.values(), epsilon = 1e-12);
}

#[test]
fn parallel_split_search_gives_the_same_tree() {
    let (x, y) = data(6000, 12, 4);
    let (xt, w) = prepare(x.view(), y.view(), None).unwrap();
    let p = TreeParams::default();
    let seq = fit_regression(xt.view(), y.as_slice().unwrap(), &w, &p, false).unwrap();
    let par = fit_regression(xt.view(), y.as_slice().unwrap(), &w, &p, true).unwrap();
    assert_eq!(seq, par);
}

#[test]
fn feature_sampling_is_seeded() {
    let (x, y) = data(500, 9, 5);
    let y = classes(&y);
    let fit = |seed| {
        DecisionTreeClassifier::new()
            .criterion(ClassCriterion::Entropy)
            .max_features(MaxFeatures::Sqrt)
            .random_state(seed)
            .fit(x.view(), y.view())
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    assert_ne!(fit(1), fit(2));
    // Still a perfect fit on the training data (distinct rows).
    assert_eq!(
        fit(3).predict_class(x.view()).unwrap(),
        y.mapv(|c| c as usize)
    );
}

#[test]
fn errors() {
    let (x, y) = data(20, 2, 6);
    let r = DecisionTreeRegressor::new();
    assert!(r.fit(x.view(), y.slice(s![..10])).is_err());
    let mut bad = x.clone();
    bad[[0, 0]] = f32::NAN;
    assert!(r.fit(bad.view(), y.view()).is_err());
    assert!(
        r.clone()
            .max_depth(Some(0))
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(
        r.clone()
            .min_samples_split(1)
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(
        r.clone()
            .min_samples_leaf(0)
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(
        r.clone()
            .max_features(MaxFeatures::Count(3))
            .fit(x.view(), y.view())
            .is_err()
    );
    assert!(
        r.clone()
            .max_features(MaxFeatures::Fraction(0.))
            .fit(x.view(), y.view())
            .is_err()
    );
    let t = r.fit(x.view(), y.view()).unwrap();
    assert!(t.predict(Array2::zeros((3, 5)).view()).is_err());
    let w = Array1::from_elem(20, -1.);
    assert!(r.fit_weighted(x.view(), y.view(), Some(w.view())).is_err());
}
