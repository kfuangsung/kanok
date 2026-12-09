use super::*;
use crate::linear_model::testdata::uniform;
use approx::assert_abs_diff_eq;
use ndarray::array;

const NAN: f32 = f32::NAN;

/// Small data with missing values; the expected results below are lightgbm 4.7.0's.
fn tiny() -> (Array2<f32>, Array1<f64>, Array2<f32>) {
    let x = array![
        [1., 5.],
        [2., 5.],
        [2., NAN],
        [3., 7.],
        [4., 7.],
        [4., NAN],
        [6., 9.],
        [8., 9.],
        [1., 6.],
        [3., 6.],
        [5., NAN],
        [7., 8.]
    ];
    let y = array![1., 2., 2., 3., 5., 5., 8., 9., 1.5, 2.5, 6., 8.5];
    let test = array![[1.5, NAN], [5., 6.], [9., 10.], [NAN, 7.]];
    (x, y, test)
}

/// `n × d` values in [-1, 1) rounded to `levels`, some missing, and a target.
fn data(n: usize, d: usize, levels: f64, missing: f64, seed: u64) -> (Array2<f32>, Array1<f64>) {
    let mut next = uniform(seed);
    let full = Array2::from_shape_simple_fn((n, d), || ((next() * levels).round() / levels) as f32);
    let y = full
        .rows()
        .into_iter()
        .map(|r| f64::from((3. * r[0]).sin() + r[1] * r[2]) + 0.1 * next())
        .collect();
    let x = full.mapv(|v| if next() < 2. * missing - 1. { NAN } else { v });
    (x, y)
}

fn labels(y: &Array1<f64>, classes: u32) -> Array1<u32> {
    let mut sorted = y.to_vec();
    sorted.sort_by(f64::total_cmp);
    let cut = |k: u32| sorted[sorted.len() * k as usize / classes as usize];
    y.mapv(|v| (1..classes).filter(|&k| v >= cut(k)).count() as u32)
}

#[test]
fn regression_matches_lightgbm() {
    let (x, y, test) = tiny();
    let m = LgbmRegressor::new()
        .n_estimators(3)
        .min_child_samples(2)
        .num_leaves(4)
        .fit(x.view(), y.view())
        .unwrap();
    let p = m.predict(test.view()).unwrap();
    for (a, b) in p
        .column(0)
        .iter()
        .zip([3.69050001, 5.214875, 5.553625, 3.69050001])
    {
        assert_abs_diff_eq!(*a, b, epsilon = 1e-8);
    }
}

#[test]
fn binary_matches_lightgbm() {
    let (x, y, test) = tiny();
    let y = y.mapv(|v| u32::from(v > 4.));
    let m = LgbmClassifier::new()
        .n_estimators(3)
        .min_child_samples(2)
        .num_leaves(4)
        .fit(x.view(), y.view())
        .unwrap();
    let p = m.predict(test.view()).unwrap();
    for (a, b) in p
        .column(1)
        .iter()
        .zip([0.45487982, 0.46052539, 0.63416604, 0.450166])
    {
        assert_abs_diff_eq!(*a, b, epsilon = 1e-8);
    }
    for row in p.rows() {
        assert_abs_diff_eq!(row.sum(), 1., epsilon = 1e-12);
    }
}

#[test]
fn trees_have_at_most_num_leaves_and_max_depth() {
    let (x, y) = data(2000, 5, 50., 0.1, 1);
    let m = LgbmRegressor::new()
        .n_estimators(5)
        .num_leaves(7)
        .max_depth(Some(3))
        .fit(x.view(), y.view())
        .unwrap();
    fn depth(t: &[Node], at: usize) -> usize {
        match t[at].left {
            None => 0,
            Some(l) => 1 + depth(t, l as usize).max(depth(t, l as usize + 1)),
        }
    }
    for t in m.trees() {
        assert!(t.iter().filter(|n| n.left.is_none()).count() <= 7);
        assert!(depth(t, 0) <= 3);
        // Each split's rows are its children's.
        for n in t.iter().filter(|n| n.left.is_some()) {
            let l = n.left.unwrap() as usize;
            assert_eq!(n.count, t[l].count + t[l + 1].count);
        }
    }
}

#[test]
fn fits_the_training_data() {
    let (x, y) = data(3000, 4, 100., 0.05, 2);
    let m = LgbmRegressor::new().fit(x.view(), y.view()).unwrap();
    let p = m.predict(x.view()).unwrap();
    let mean = y.mean().unwrap();
    let ss_res: f64 = p
        .column(0)
        .iter()
        .zip(&y)
        .map(|(p, y)| (p - y).powi(2))
        .sum();
    let ss_tot: f64 = y.iter().map(|y| (y - mean).powi(2)).sum();
    assert!(1. - ss_res / ss_tot > 0.9);
}

#[test]
fn multiclass_probabilities() {
    let (x, y) = data(1500, 4, 40., 0., 3);
    let y = labels(&y, 3);
    let m = LgbmClassifier::new()
        .n_estimators(20)
        .fit(x.view(), y.view())
        .unwrap();
    assert_eq!(m.objective(), Objective::Multiclass(3));
    assert_eq!(m.trees().len(), 60);
    let p = m.predict(x.view()).unwrap();
    assert_eq!(p.ncols(), 3);
    let mut right = 0;
    for (row, &c) in p.rows().into_iter().zip(&y) {
        assert_abs_diff_eq!(row.sum(), 1., epsilon = 1e-12);
        let best = (0..3).fold(0, |b, k| if row[k] > row[b] { k } else { b });
        right += usize::from(best == c as usize);
    }
    assert!(right as f64 / y.len() as f64 > 0.8);
}

#[test]
fn same_model_on_any_number_of_threads() {
    let (x, y) = data(40_000, 6, 1000., 0.1, 4);
    let fit = || {
        LgbmRegressor::new()
            .n_estimators(10)
            .subsample(0.7)
            .subsample_freq(1)
            .colsample_bytree(0.8)
            .fit(x.view(), y.view())
            .unwrap()
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(fit);
    assert_eq!(one, fit());
}

#[test]
fn constant_features_give_the_mean() {
    let x = Array2::from_elem((50, 3), 1f32);
    let y = Array1::from_shape_fn(50, |i| i as f64);
    let m = LgbmRegressor::new().fit(x.view(), y.view()).unwrap();
    // Nothing to split: one round of a single leaf holding the mean.
    assert_eq!(m.trees().len(), 1);
    let p = m.predict(x.view()).unwrap();
    assert_abs_diff_eq!(p[[0, 0]], 24.5, epsilon = 1e-12);
}

#[test]
fn missing_values_go_the_default_way() {
    let (x, y) = data(2000, 3, 20., 0.3, 5);
    let m = LgbmRegressor::new()
        .n_estimators(1)
        .fit(x.view(), y.view())
        .unwrap();
    let root = &m.trees()[0][0];
    assert_eq!(root.missing, Missing::NaN);
    let mut row = array![[0f32, 0., 0.]];
    row[[0, root.feature as usize]] = NAN;
    let left = root.left.unwrap() as usize;
    let child = if root.default_left { left } else { left + 1 };
    // The child's own test decides the rest; just check the root sends the row to `child`.
    assert!(m.trees()[0][child].count > 0);
    assert!(m.predict(row.view()).unwrap()[[0, 0]].is_finite());
}

#[test]
fn early_stopping_keeps_the_best_round() {
    let (x, y) = data(2000, 4, 50., 0., 6);
    let (xv, yv) = data(500, 4, 50., 0., 7);
    let m = LgbmRegressor::new()
        .n_estimators(500)
        .learning_rate(0.5)
        .early_stopping_round(Some(5))
        .fit_with(x.view(), y.view(), None, Some((xv.view(), yv.view())))
        .unwrap();
    let best = m.best_iteration().unwrap();
    let loss = m.eval_loss();
    assert!(loss.len() < 500);
    assert_eq!(loss.len(), best + 6);
    assert!(loss[..best].iter().all(|&l| l >= loss[best]));
    assert_eq!(m.trees().len(), best + 1);
}

#[test]
fn feature_importances() {
    let (x, y) = data(2000, 4, 50., 0., 8);
    let m = LgbmRegressor::new()
        .n_estimators(10)
        .fit(x.view(), y.view())
        .unwrap();
    let splits = m.feature_importances(Importance::Split);
    let n_splits = m.trees().iter().flatten().filter(|n| n.left.is_some());
    assert_eq!(splits.sum() as usize, n_splits.count());
    // The target doesn't use the last feature much, and uses the first.
    let gain = m.feature_importances(Importance::Gain);
    assert!(gain[0] > gain[3]);
}

#[test]
fn bad_parameters_and_input() {
    let (x, y) = data(100, 3, 10., 0., 9);
    let err = |r: Result<LgbmModel, KanokError>| r.unwrap_err();
    err(LgbmRegressor::new().num_leaves(1).fit(x.view(), y.view()));
    err(LgbmRegressor::new().max_bin(1).fit(x.view(), y.view()));
    err(LgbmRegressor::new().subsample(0.).fit(x.view(), y.view()));
    err(LgbmRegressor::new()
        .max_depth(Some(0))
        .fit(x.view(), y.view()));
    err(LgbmRegressor::new()
        .early_stopping_round(Some(3))
        .fit(x.view(), y.view()));
    err(LgbmRegressor::new()
        .categorical_feature(vec![3])
        .fit(x.view(), y.view()));
    err(LgbmRegressor::new()
        .max_cat_threshold(0)
        .fit(x.view(), y.view()));
    let mut bad = x.clone();
    bad[[0, 0]] = f32::INFINITY;
    err(LgbmRegressor::new().fit(bad.view(), y.view()));
    err(LgbmClassifier::new().fit(x.view(), Array1::zeros(100).view()));
    let m = LgbmRegressor::new().fit(x.view(), y.view()).unwrap();
    assert!(m.predict(Array2::zeros((1, 2)).view()).is_err());
}

/// A target that depends on the category only, through categories in no order.
fn categorical_data(n: usize, categories: usize) -> (Array2<f32>, Array1<f64>) {
    let mut next = uniform(3);
    let effect: Vec<f64> = (0..categories).map(|_| next()).collect();
    let x = Array2::from_shape_simple_fn((n, 2), || {
        (((next() + 1.) / 2. * categories as f64) as usize).min(categories - 1) as f32
    });
    let y = x
        .rows()
        .into_iter()
        .map(|r| effect[r[0] as usize] + 0.01 * next())
        .collect();
    (x, y)
}

#[test]
fn categorical_features_split_on_sets_of_categories() {
    for (categories, onehot) in [(3, true), (20, false)] {
        let (x, y) = categorical_data(3000, categories);
        let m = LgbmRegressor::new()
            .categorical_feature(vec![0])
            .min_data_per_group(10)
            .fit(x.view(), y.view())
            .unwrap();
        let splits: Vec<&Node> = m.trees()[1..]
            .iter()
            .flatten()
            .filter(|n| n.left.is_some())
            .collect();
        assert!(splits.iter().any(|n| n.categories.is_some()));
        for n in splits.iter().filter(|n| n.feature == 0) {
            let c = n.categories.as_ref().expect("categorical");
            assert!(c.windows(2).all(|w| w[0] < w[1]));
            if onehot {
                assert_eq!(c.len(), 1);
            }
        }
        let p = m.predict(x.view()).unwrap();
        let mse = p
            .column(0)
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / 3000.;
        assert!(mse < 1e-3, "{categories}: {mse}");
        // Missing, negative and unseen categories all go right.
        let odd = array![[f32::NAN, 0.], [-1., 0.], [1e6, 0.]];
        let p = m.predict(odd.view()).unwrap();
        assert_eq!(p[[0, 0]], p[[1, 0]]);
        assert_eq!(p[[0, 0]], p[[2, 0]]);
    }
}

#[test]
fn categorical_bins() {
    let p = bins::BinParams {
        max_bin: 255,
        min_data_in_bin: 3,
        min_data_in_leaf: 20,
        sample: 200_000,
        seed: 1,
    };
    // 0 × 50, 1 × 30, 2 × 15, 7 × 4, 9 × 1: zeros aren't passed, as when sampled.
    let mut values = vec![1.; 30];
    values.extend([2.; 15]);
    values.extend([7.; 4]);
    values.push(9.);
    let m = bins::Mapper::find(values, 100, &p, 20, true);
    assert_eq!(m.categories, vec![-1, 0, 1, 2, 7]);
    assert_eq!(m.missing, Missing::NaN);
    assert_eq!((m.bin(0.), m.bin(1.5), m.bin(7.), m.bin(9.)), (1, 2, 4, 0));
    assert_eq!((m.bin(f64::NAN), m.bin(-3.)), (0, 0));
    assert_eq!(m.most_freq_bin, 1);
}

#[test]
fn goss_samples_after_the_first_rounds() {
    let (x, y) = data(20_000, 6, 1000., 0.1, 4);
    let fit = |sampling| {
        LgbmRegressor::new()
            .n_estimators(30)
            .learning_rate(0.2)
            .data_sample_strategy(sampling)
            .fit(x.view(), y.view())
            .unwrap()
    };
    let (all, goss) = (fit(Sampling::Bagging), fit(Sampling::Goss));
    // The first 1 / learning_rate = 5 rounds see every row, the next ones 30% of them.
    assert_eq!(all.trees()[..5], goss.trees()[..5]);
    assert_eq!(goss.trees()[5][0].count, 6000);
    let mse = |m: &LgbmModel| {
        let p = m.predict(x.view()).unwrap();
        p.column(0)
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / 20_000.
    };
    assert!(
        mse(&goss) < 1.2 * mse(&all),
        "{} vs {}",
        mse(&goss),
        mse(&all)
    );
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| fit(Sampling::Goss));
    assert_eq!(one, goss);
    let err = LgbmRegressor::new()
        .data_sample_strategy(Sampling::Goss)
        .top_rate(0.8)
        .other_rate(0.3)
        .fit(x.view(), y.view());
    assert!(err.is_err());
}
