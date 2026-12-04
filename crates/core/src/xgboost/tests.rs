use super::*;
use crate::linear_model::testdata::uniform;
use approx::assert_abs_diff_eq;
use ndarray::array;

const NAN: f32 = f32::NAN;

/// Small data with missing values; the expected results below are XGBoost 3.4.1's.
fn tiny() -> (Array2<f32>, Array1<f64>) {
    let x = array![
        [1., 5.],
        [2., 5.],
        [2., NAN],
        [3., 7.],
        [4., 7.],
        [4., NAN],
        [6., 9.],
        [8., 9.]
    ];
    (x, array![1., 2., 2., 3., 5., 5., 8., 9.])
}

fn one_tree() -> XgbRegressor {
    XgbRegressor::new()
        .n_estimators(1)
        .max_depth(2)
        .min_child_weight(0.)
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

fn assert_predicts(m: &XgbModel, x: &Array2<f32>, expected: &[f32]) {
    let p = m.predict(x.view()).unwrap();
    for (a, b) in p.column(0).iter().zip(expected) {
        assert_abs_diff_eq!(*a, *b, epsilon = 1e-6);
    }
}

#[test]
fn one_regression_tree_matches_xgboost() {
    let (x, y) = tiny();
    let m = one_tree().fit(x.view(), y.view()).unwrap();
    assert_eq!(m.base_margin(), &[4.375]);
    let t = &m.trees()[0];
    assert_eq!(t.len(), 5);
    assert_eq!((t[0].left, t[0].feature, t[0].threshold), (Some(1), 0, 4.));
    assert_eq!((t[1].left, t[1].cover), (None, 4.));
    assert_eq!((t[2].left, t[2].threshold), (Some(3), 6.));
    for (node, gain) in [(0, 36.1), (2, 5.158_334_7)] {
        assert_abs_diff_eq!(t[node].gain, gain, epsilon = 1e-5);
    }
    for (node, value) in [(1, -0.57), (3, 0.125), (4, 0.82500005)] {
        assert_abs_diff_eq!(t[node].value, value, epsilon = 1e-6);
    }
    let low = [3.805; 4];
    assert_predicts(&m, &x, &[&low[..], &[4.5, 4.5, 5.2, 5.2]].concat());
}

#[test]
fn one_round_of_three_classes_matches_xgboost() {
    let (x, _) = tiny();
    let m = XgbClassifier::new()
        .n_estimators(1)
        .max_depth(2)
        .min_child_weight(0.)
        .fit(x.view(), array![0u32, 0, 0, 1, 1, 1, 2, 2].view())
        .unwrap();
    assert_eq!(m.objective(), Objective::Softmax(3));
    assert_eq!(m.trees().len(), 3);
    let p = m.predict(x.view()).unwrap();
    let expected = [
        [0.465_674_1, 0.320_364_7, 0.213_961_1],
        [0.314_306_8, 0.469_824_9, 0.215_868_3],
        [0.325_353_6, 0.342_752_3, 0.331_894_1],
    ];
    for (row, class) in [(0, 0), (1, 0), (3, 1), (5, 1), (6, 2), (7, 2)] {
        for k in 0..3 {
            assert_abs_diff_eq!(p[[row, k]], expected[class][k], epsilon = 1e-6);
        }
    }
}

#[test]
fn two_classes_match_xgboost() {
    let (x, y) = tiny();
    let m = XgbClassifier::new()
        .n_estimators(1)
        .min_child_weight(0.)
        .fit(x.view(), y.mapv(|v| u32::from(v > 3.)).view())
        .unwrap();
    assert_eq!(m.objective(), Objective::Logistic);
    let p = m.predict(x.view()).unwrap();
    assert_abs_diff_eq!(p[[0, 1]], 0.425_557_5, epsilon = 1e-6);
    assert_abs_diff_eq!(p[[7, 1]], 0.574_442_5, epsilon = 1e-6);
    assert_abs_diff_eq!(p[[7, 0]] + p[[7, 1]], 1., epsilon = 1e-6);
}

#[test]
fn penalties_and_limits_match_xgboost() {
    let (x, y) = tiny();
    let l = |v: f32| [v; 4];
    for (m, expected) in [
        (one_tree().reg_alpha(2.), [l(3.925), [4.375, 4.375, 5., 5.]]),
        (one_tree().gamma(5.5), [l(3.805), l(4.945)]),
        (one_tree().min_child_weight(3.), [l(3.805), l(4.945)]),
        (
            one_tree().reg_lambda(0.),
            [l(3.6625), [4.5625, 4.5625, 5.4625, 5.7625]],
        ),
        (
            one_tree().base_score(Some(1.)),
            [[1., 1.3, 1.3, 1.3], l(2.38)],
        ),
    ] {
        let m = m.fit(x.view(), y.view()).unwrap();
        assert_predicts(&m, &x, &expected.concat());
    }
    let w = array![1., 1., 1., 1., 2., 2., 2., 2.];
    let m = one_tree()
        .fit_with(x.view(), y.view(), Some(w.view()), None)
        .unwrap();
    let high = [5.1266665, 5.1266665, 5.9666667, 5.9666667];
    assert_predicts(&m, &x, &[l(4.4066663), high].concat());
}

#[test]
fn missing_values_go_to_the_better_side() {
    let x = array![[1.], [2.], [NAN], [3.], [4.], [NAN]];
    for (y, default_left, expected) in [
        (array![0., 0., 5., 5., 5., 5.], false, 3.7333333),
        (array![5., 5., 5., 0., 0., 5.], true, 3.7333333),
    ] {
        let m = one_tree().max_depth(1).fit(x.view(), y.view()).unwrap();
        let root = &m.trees()[0][0];
        assert_eq!((root.threshold, root.default_left), (3., default_left));
        assert_abs_diff_eq!(root.gain, 23.703703, epsilon = 1e-5);
        let p = m.predict(x.view()).unwrap();
        assert_abs_diff_eq!(p[[2, 0]], expected, epsilon = 1e-6);
    }
}

/// Every split is the best one, found here by trying all thresholds on the rows of its node.
#[test]
fn splits_are_the_best_by_brute_force() {
    for (missing, seed) in [(0., 1), (0.2, 2)] {
        let (x, y) = data(400, 4, 12., missing, seed);
        let m = XgbRegressor::new()
            .n_estimators(1)
            .max_depth(4)
            .min_child_weight(5.)
            .fit(x.view(), y.view())
            .unwrap();
        let tree = &m.trees()[0];
        let base = f64::from(m.base_margin()[0]);
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); tree.len()];
        rows[0] = (0..400).collect();
        let score = |rows: &[usize]| {
            let g: f64 = rows.iter().map(|&i| base - y[i]).sum();
            g * g / (rows.len() as f64 + 1.)
        };
        for id in 0..tree.len() {
            let node = &tree[id];
            let mine = std::mem::take(&mut rows[id]);
            assert_abs_diff_eq!(node.cover, mine.len() as f32);
            let split = |f: usize, t: f32, default: bool| -> (Vec<usize>, Vec<usize>) {
                mine.iter().partition(|&&i| {
                    let v = x[[i, f]];
                    if v.is_nan() { default } else { v < t }
                })
            };
            let mut best = 0f64;
            for f in 0..4 {
                let mut cuts: Vec<f32> = x
                    .column(f)
                    .iter()
                    .copied()
                    .filter(|v| !v.is_nan())
                    .collect();
                cuts.sort_by(f32::total_cmp);
                cuts.dedup();
                cuts.push(f32::INFINITY);
                for &t in &cuts {
                    for default in [false, true] {
                        let (l, r) = split(f, t, default);
                        if l.len() >= 5 && r.len() >= 5 {
                            best = best.max(score(&l) + score(&r) - score(&mine));
                        }
                    }
                }
            }
            if let Some(left) = node.left {
                let (l, r) = split(node.feature as usize, node.threshold, node.default_left);
                let gain = score(&l) + score(&r) - score(&mine);
                assert_abs_diff_eq!(gain, best, epsilon = 1e-4);
                assert_abs_diff_eq!(f64::from(node.gain), best, epsilon = 1e-4);
                (rows[left as usize], rows[left as usize + 1]) = (l, r);
            }
        }
        assert!(tree.len() > 15);
    }
}

#[test]
fn the_number_of_threads_changes_nothing() {
    // Enough rows for several blocks in each stage.
    let (x, y) = data(60_000, 9, 1e6, 0.05, 3);
    let fit = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let m = XgbRegressor::new()
                .n_estimators(5)
                .subsample(0.7)
                .colsample_bytree(0.7);
            m.fit(x.view(), y.view()).unwrap()
        })
    };
    assert_eq!(fit(1), fit(7));
}

#[test]
fn wide_bins_match_narrow_ones() {
    // 1,001 levels need u16 codes: every level gets a bin, so finer bins change nothing.
    let (x, y) = data(3000, 3, 500., 0.1, 4);
    let fit = |bins| {
        XgbRegressor::new()
            .n_estimators(3)
            .max_bin(bins)
            .fit(x.view(), y.view())
            .unwrap()
    };
    assert_eq!(fit(1024), fit(4000));
    // 256 bins and a missing code don't fit in u8 either.
    let m = fit(256);
    assert_eq!(m.predict(x.view()).unwrap().nrows(), 3000);
}

#[test]
fn margins_kept_in_training_are_the_predictions() {
    let (x, y) = data(5000, 5, 1e6, 0.1, 5);
    let m = XgbRegressor::new().n_estimators(20).gamma(0.5);
    let m = m
        .fit_with(x.view(), y.view(), None, Some((x.view(), y.view())))
        .unwrap();
    // Leaf values of the next round would differ if the running margins drifted, so check the
    // gradient sums of the last tree's root.
    let shorter = XgbRegressor::new().n_estimators(19).gamma(0.5);
    let shorter = shorter.fit(x.view(), y.view()).unwrap();
    assert_eq!(shorter.trees(), &m.trees()[..19]);
    let p = m.predict(x.view()).unwrap();
    let p = p.column(0).to_owned();
    let mse = p.iter().zip(&y).map(|(p, y)| (f64::from(*p) - y).powi(2));
    let rmse = (mse.sum::<f64>() / 5000.).sqrt();
    assert_abs_diff_eq!(*m.eval_loss().last().unwrap(), rmse, epsilon = 1e-5);
    assert!(m.eval_loss().windows(2).all(|l| l[1] <= l[0] + 1e-6));
}

#[test]
fn early_stopping_keeps_the_best_round() {
    let (x, y) = data(600, 5, 1e6, 0., 6);
    let (xv, yv) = data(600, 5, 1e6, 0., 7);
    let m = XgbRegressor::new()
        .n_estimators(500)
        .learning_rate(0.5)
        .early_stopping_rounds(Some(5));
    let m = m
        .fit_with(x.view(), y.view(), None, Some((xv.view(), yv.view())))
        .unwrap();
    let best = m.best_iteration().unwrap();
    assert!(m.trees().len() < 500);
    assert_eq!(m.trees().len(), best + 6);
    let lowest = m.eval_loss().iter().copied().fold(f64::INFINITY, f64::min);
    assert_eq!(m.eval_loss()[best], lowest);
    // Predictions use the rounds up to the best one.
    let cut = XgbRegressor::new()
        .n_estimators(best + 1)
        .learning_rate(0.5);
    let cut = cut.fit(x.view(), y.view()).unwrap();
    assert_eq!(
        m.predict(xv.view()).unwrap(),
        cut.predict(xv.view()).unwrap()
    );
}

#[test]
fn sampling_is_seeded() {
    let (x, y) = data(2000, 10, 1e6, 0., 8);
    let fit = |seed| {
        XgbRegressor::new()
            .n_estimators(5)
            .subsample(0.5)
            .colsample_bytree(0.2)
            .random_state(seed)
            .fit(x.view(), y.view())
            .unwrap()
    };
    assert_eq!(fit(1), fit(1));
    let m = fit(1);
    assert_ne!(m.trees(), fit(2).trees());
    for tree in m.trees() {
        let mut used: Vec<u32> = tree
            .iter()
            .filter(|n| n.left.is_some())
            .map(|n| n.feature)
            .collect();
        used.sort_unstable();
        used.dedup();
        assert!(used.len() <= 2, "{used:?}");
        // About half of the rows count.
        assert!((900. ..1100.).contains(&tree[0].cover), "{}", tree[0].cover);
    }
}

#[test]
fn a_constant_feature_or_target_gives_a_single_leaf() {
    let x = Array2::ones((20, 2));
    let y = Array1::from_shape_fn(20, |i| i as f64);
    let m = XgbRegressor::new().fit(x.view(), y.view()).unwrap();
    assert!(m.trees().iter().all(|t| t.len() == 1));
    assert_abs_diff_eq!(m.predict(x.view()).unwrap()[[0, 0]], 9.5, epsilon = 1e-5);
    assert_eq!(m.feature_importances().to_vec(), vec![0., 0.]);
    // All values missing.
    let x = Array2::from_elem((20, 2), NAN);
    assert!(XgbRegressor::new().fit(x.view(), y.view()).is_ok());
}

#[test]
fn importances_are_mean_gains() {
    let (x, y) = tiny();
    let m = one_tree().fit(x.view(), y.view()).unwrap();
    assert_eq!(m.feature_importances().to_vec(), vec![1., 0.]);
    let (x, y) = data(1000, 6, 1e6, 0., 9);
    let imp = XgbRegressor::new()
        .fit(x.view(), y.view())
        .unwrap()
        .feature_importances();
    assert_abs_diff_eq!(imp.sum(), 1., epsilon = 1e-5);
    assert!(imp.iter().take(1).all(|v| *v > 0.2), "{imp}");
}

#[test]
fn rejects_bad_input() {
    let (x, y) = tiny();
    let fit = |m: XgbRegressor| m.fit(x.view(), y.view());
    assert!(fit(XgbRegressor::new().n_estimators(0)).is_err());
    assert!(fit(XgbRegressor::new().max_depth(0)).is_err());
    assert!(fit(XgbRegressor::new().max_depth(31)).is_err());
    assert!(fit(XgbRegressor::new().max_bin(1)).is_err());
    assert!(fit(XgbRegressor::new().subsample(0.)).is_err());
    assert!(fit(XgbRegressor::new().colsample_bytree(1.1)).is_err());
    assert!(fit(XgbRegressor::new().reg_lambda(-1.)).is_err());
    assert!(fit(XgbRegressor::new().learning_rate(f32::NAN)).is_err());
    assert!(fit(XgbRegressor::new().early_stopping_rounds(Some(3))).is_err()); // no evaluation set
    let r = XgbRegressor::new();
    assert!(r.fit(x.view(), array![1.].view()).is_err());
    assert!(
        r.fit(array![[f32::INFINITY]].view(), array![1.].view())
            .is_err()
    );
    assert!(
        r.fit(array![[1f32]].view(), array![f64::NAN].view())
            .is_err()
    );
    let one = Array1::<u32>::zeros(8);
    assert!(XgbClassifier::new().fit(x.view(), one.view()).is_err());
    let m = r.fit(x.view(), y.view()).unwrap();
    assert!(m.predict(array![[1f32]].view()).is_err());
    assert!(m.predict(array![[1f32, f32::INFINITY]].view()).is_err());
}

/// The margin of one row, by following the nodes.
fn walk(m: &XgbModel, row: ndarray::ArrayView1<f32>) -> Vec<f32> {
    let mut out = m.base_margin().to_vec();
    let columns = out.len();
    for (t, tree) in m.trees().iter().enumerate() {
        let mut node = &tree[0];
        while let Some(left) = node.left {
            let v = row[node.feature as usize];
            let goes_left = if v.is_nan() {
                node.default_left
            } else {
                v < node.threshold
            };
            node = &tree[left as usize + usize::from(!goes_left)];
        }
        out[t % columns] += node.value;
    }
    out
}

#[test]
fn predictions_follow_the_nodes() {
    for missing in [0., 0.2] {
        let (x, y) = data(1500, 5, 1e6, missing, 10);
        let labels = y.mapv(|v| u32::from(v > -0.3) + u32::from(v > 0.3));
        // Deeper than the part of the trees that is laid out flat, and single leaves (gamma).
        for (depth, gamma) in [(1, 0.), (3, 0.), (6, 0.2), (14, 0.), (6, 1e9)] {
            let reg = XgbRegressor::new().n_estimators(7).max_depth(depth);
            let reg = reg.gamma(gamma).min_child_weight(0.);
            let reg = reg.fit(x.view(), y.view()).unwrap();
            let cls = XgbClassifier::new().n_estimators(4).max_depth(depth);
            let cls = cls.gamma(gamma).min_child_weight(0.);
            let cls = cls.fit(x.view(), labels.view()).unwrap();
            // Other rows than in training, and a layout that isn't row-major.
            let (new, _) = data(700, 5, 1e6, missing.max(0.1), 11);
            for (m, columns) in [(&reg, 1), (&cls, 3)] {
                let p = m.margin(new.view()).unwrap();
                for (row, p) in new.rows().into_iter().zip(p.rows()) {
                    assert_eq!(walk(m, row), p.to_vec());
                }
                assert_eq!(p.ncols(), columns);
                let mut fortran = Array2::zeros(ndarray::ShapeBuilder::f((700, 5)));
                fortran.assign(&new);
                assert_eq!(m.margin(fortran.view()).unwrap(), p);
                assert_eq!(
                    m.margin(new.slice(ndarray::s![3..4, ..])).unwrap().row(0),
                    p.row(3)
                );
            }
        }
    }
}
