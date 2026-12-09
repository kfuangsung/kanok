"""kanok's LightGBM against the lightgbm library (``boosting_type="gbdt"``).

kanok finds the bins as LightGBM does, on the same sample of rows, and draws bags and features with
LightGBM's generator, so the trees must agree node by node: the same features, thresholds and row
counts, with gains and leaf values equal up to rounding. Two splits can be exactly as good (two
features that divide a leaf the same way); rounding then decides, so the data here is chosen to make
that rare.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

lgb = pytest.importorskip("lightgbm")
sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import make_classification, make_friedman1  # noqa: E402
from sklearn.model_selection import GridSearchCV, train_test_split  # noqa: E402

import kanok  # noqa: E402
from kanok._base import NotFittedError  # noqa: E402


def dataset(kind, n=3000, d=6, levels=64, missing=0.0, seed=0):
    """``levels`` distinct values per feature, some of them missing."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, levels, size=(n, d)).astype(np.float32) / levels
    full = X.copy()
    X[rng.random(X.shape) < missing] = np.nan
    score = np.sin(4 * full[:, 0]) + 2 * full[:, 1] * full[:, 2] + full[:, 3] + 0.3 * rng.normal(size=n)
    if kind == "regression":
        return X, score
    return X, np.digitize(score, np.quantile(score, np.arange(1, kind) / kind))


def signed(n, d=6, seed=0):
    """Continuous values of both signs, a third of them zero and a few missing."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[rng.random(X.shape) < 0.3] = 0
    X[rng.random(X.shape) < 0.02] = np.nan
    full = np.nan_to_num(X)
    return X, 2 * full[:, 0] + full[:, 1] ** 2 + np.sin(full[:, 2]) + 0.1 * rng.normal(size=n)


def pair(kind, **params):
    """kanok's and lightgbm's estimator with the same parameters."""
    ours, ref = (
        (kanok.LGBMRegressor, lgb.LGBMRegressor)
        if kind == "regression"
        else (kanok.LGBMClassifier, lgb.LGBMClassifier)
    )
    return ours(**params), ref(n_jobs=1, verbose=-1, **params)


def assert_same_trees(ours, ref, X, gain_tol=1e-4, value_tol=1e-6):
    """Walks both models' trees together, with the training rows ``X``; returns the number of splits
    compared. Where no training row is missing, LightGBM's choice of side for missing values is down to
    rounding, so it is compared only where some are."""
    theirs = ref.booster_.dump_model()["tree_info"]
    assert ours._model.n_trees == len(theirs)
    compared = 0
    for t, info in enumerate(theirs):
        a = ours._model.tree(t)
        todo = [(0, info["tree_structure"], np.arange(len(X)))]
        while todo:
            i, b, rows = todo.pop()
            if "split_index" not in b:
                assert a["left"][i] < 0, (t, i)
                assert a["value"][i] == pytest.approx(b["leaf_value"], rel=value_tol, abs=1e-9), (t, i)
                continue
            assert a["left"][i] >= 0, (t, i)
            categories = a["categories"][i]
            if b["decision_type"] == "==":
                theirs = sorted(int(c) for c in b["threshold"].split("||"))
                same = a["feature"][i] == b["split_feature"] and categories == theirs
                assert same, (t, i, a["feature"][i], b["split_feature"], categories, theirs, a["gain"][i], b["split_gain"])
            else:
                threshold = np.inf if b["threshold"] >= 1e300 else b["threshold"]
                same = categories is None and a["feature"][i] == b["split_feature"]
                same = same and a["threshold"][i] == pytest.approx(threshold, rel=1e-12)
                assert same, (t, i, a["feature"][i], b["split_feature"], a["gain"][i], b["split_gain"])
            assert a["gain"][i] == pytest.approx(b["split_gain"], rel=gain_tol, abs=1e-6), (t, i)
            assert a["count"][i] == b["internal_count"], (t, i)
            # lightgbm writes this one with 6 digits.
            assert a["value"][i] == pytest.approx(b["internal_value"], rel=1e-5, abs=1e-9), (t, i)
            nan = b["missing_type"] == "NaN"
            assert a["missing_nan"][i] == nan, (t, i)
            column = X[rows, a["feature"][i]].astype(np.float64)
            missing = np.isnan(column)
            if categories is not None:
                goes = np.isin(np.where(missing, -1, column).astype(np.int64), categories)
            else:
                if nan and missing.any():
                    assert a["default_left"][i] == b["default_left"], (t, i)
                goes = np.where(missing, a["default_left"][i] if nan else 0 <= threshold, column <= threshold)
            compared += 1
            left = a["left"][i]
            todo.append((left, b["left_child"], rows[goes]))
            todo.append((left + 1, b["right_child"], rows[~goes]))
    return compared


def assert_same_predictions(ours, ref, X, kind):
    if kind == "regression":
        np.testing.assert_allclose(ours.predict(X), ref.predict(X), rtol=1e-9, atol=1e-12)
    else:
        np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), rtol=1e-9, atol=1e-12)


PARAMS = [
    {},
    {"num_leaves": 15, "min_child_samples": 40, "learning_rate": 0.2},
    {"num_leaves": 63, "max_depth": 5, "min_child_samples": 10},
    {"reg_alpha": 2.0, "reg_lambda": 5.0, "min_split_gain": 0.5},
    {"max_bin": 32, "min_child_weight": 5.0},
]


@pytest.mark.parametrize("kind", ["regression", 2, 3])
@pytest.mark.parametrize("missing", [0.0, 0.15])
@pytest.mark.parametrize("params", PARAMS)
def test_same_trees(kind, missing, params):
    X, y = dataset(kind, missing=missing)
    ours, ref = pair(kind, n_estimators=10, **params)
    ours.fit(X, y), ref.fit(X, y)
    assert assert_same_trees(ours, ref, X) > 50
    new, _ = dataset(kind, missing=missing, seed=1)
    for data in [X, new]:
        assert_same_predictions(ours, ref, data, kind)


@pytest.mark.parametrize("kind", ["regression", 2, 4])
def test_same_trees_with_weights(kind):
    X, y = dataset(kind, missing=0.1)
    w = np.random.default_rng(3).uniform(0.2, 3.0, len(y))
    ours, ref = pair(kind, n_estimators=8)
    ours.fit(X, y, sample_weight=w), ref.fit(X, y, sample_weight=w)
    assert assert_same_trees(ours, ref, X) > 50
    assert_same_predictions(ours, ref, X, kind)


@pytest.mark.parametrize("kind", ["regression", 2])
def test_same_trees_on_signed_values_with_zeros(kind):
    X, y = signed(5000)
    if kind == 2:
        y = (y > np.median(y)).astype(int)
    ours, ref = pair(kind, n_estimators=10)
    ours.fit(X, y), ref.fit(X, y)
    assert assert_same_trees(ours, ref, X) > 100
    # Not on new data: where a leaf had no missing values, their side is down to rounding.
    assert_same_predictions(ours, ref, X, kind)


@pytest.mark.parametrize(
    "params",
    [
        {"subsample": 0.7, "subsample_freq": 2},
        {"subsample": 0.5, "subsample_freq": 1, "random_state": 11},
        {"colsample_bytree": 0.5},
        {"colsample_bytree": 0.6, "subsample": 0.8, "subsample_freq": 3, "random_state": 2026},
        {"subsample_for_bin": 1000},
        {"subsample_for_bin": 1000, "random_state": 5},
    ],
)
def test_same_draws_as_lightgbm(params):
    X, y = dataset("regression", missing=0.05)
    ours, ref = pair("regression", n_estimators=10, **params)
    ours.fit(X, y), ref.fit(X, y)
    assert assert_same_trees(ours, ref, X) > 50
    assert_same_predictions(ours, ref, X, "regression")


def categories(kind, n=4000, seed=0):
    """Two numerical features and categorical ones: 3 categories, 12 with missing and negative
    values, and 60 of very different frequencies (the rarest share bin 0)."""
    rng = np.random.default_rng(seed)
    X = np.empty((n, 5), np.float32)
    X[:, :2] = rng.integers(0, 64, size=(n, 2)) / 64
    X[:, 2] = rng.integers(0, 3, n)
    X[:, 3] = rng.integers(-1, 12, n)
    X[rng.random(n) < 0.05, 3] = np.nan
    X[:, 4] = np.minimum(rng.zipf(1.3, n) - 1, 59)
    effect3, effect4 = rng.normal(size=13), rng.normal(size=60)
    score = (
        np.sin(4 * X[:, 0])
        + X[:, 1]
        + np.array([0.5, -1.0, 1.0])[X[:, 2].astype(int)]
        + effect3[np.nan_to_num(X[:, 3], nan=-1).astype(int) + 1]
        + effect4[X[:, 4].astype(int)]
        + 0.3 * rng.normal(size=n)
    )
    if kind == "regression":
        return X, score
    return X, np.digitize(score, np.quantile(score, np.arange(1, kind) / kind))


@pytest.mark.parametrize("kind", ["regression", 2, 3])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"max_cat_to_onehot": 16, "num_leaves": 15},
        {"cat_smooth": 1.0, "cat_l2": 1.0, "min_data_per_group": 20, "max_cat_threshold": 4},
        {"reg_alpha": 1.0, "reg_lambda": 2.0, "min_child_samples": 5},
        # Categories absent from a leaf are ordered by 0 / 0, as lightgbm orders them.
        {"cat_smooth": 0.0, "min_data_per_group": 10, "max_cat_threshold": 64},
        {"max_bin": 16, "subsample": 0.7, "subsample_freq": 1, "random_state": 3},
    ],
)
def test_same_trees_with_categorical_features(kind, params):
    X, y = categories(kind)
    ours, ref = pair(kind, n_estimators=10, **params)
    ours.fit(X, y, categorical_feature=[2, 3, 4]), ref.fit(X, y, categorical_feature=[2, 3, 4])
    assert assert_same_trees(ours, ref, X) > 50
    used = [ours._model.tree(t)["categories"] for t in range(ours._model.n_trees)]
    assert sum(c is not None for tree in used for c in tree) > 20
    new = categories(kind, seed=1)[0]
    new[:5, 3] = [-5, 1e6, 0.7, 2.5, np.nan]  # negative, unseen, and fractional values
    for data in [X, new]:
        assert_same_predictions(ours, ref, data, kind)


@pytest.mark.parametrize("kind", ["regression", 2, 3])
@pytest.mark.parametrize(
    "params",
    [
        {"data_sample_strategy": "goss"},
        {"data_sample_strategy": "goss", "top_rate": 0.3, "other_rate": 0.2, "random_state": 8},
        {"boosting_type": "goss", "learning_rate": 0.5, "colsample_bytree": 0.7},
    ],
)
def test_same_trees_with_goss(kind, params):
    X, y = dataset(kind, n=5000, missing=0.05)
    ours, ref = pair(kind, n_estimators=16, **params)
    ours.fit(X, y), ref.fit(X, y)
    assert assert_same_trees(ours, ref, X) > 100
    assert_same_predictions(ours, ref, X, kind)


def test_a_class_without_rows_gets_no_trees():
    X, y = dataset(3)
    y = np.where(y == 1, 3, y)  # classes 0, 2 and 3 only: kanok's labels are 0..2, lightgbm's 0..3
    ours, ref = pair(3, n_estimators=5)
    ours.fit(X, y), ref.fit(X, y)
    np.testing.assert_array_equal(ours.classes_, ref.classes_)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), rtol=1e-9)


def test_a_constant_feature_is_never_used():
    X, y = dataset("regression")
    X[:, 2] = 7.0
    for importance_type in ("split", "gain"):
        ours, ref = pair("regression", n_estimators=5, importance_type=importance_type)
        ours.fit(X, y), ref.fit(X, y)
        assert assert_same_trees(ours, ref, X) > 50
        assert ours.feature_importances_[2] == 0
        np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, rtol=1e-5)


@pytest.mark.parametrize("kind", ["regression", 2, 3])
def test_early_stopping_stops_at_the_same_round(kind):
    X, y = dataset(kind)
    Xv, yv = dataset(kind, n=800, seed=5)
    ours, ref = pair(kind, n_estimators=400, learning_rate=0.4)
    ours.set_params(early_stopping_round=5).fit(X, y, eval_set=[(Xv, yv)])
    ref.fit(X, y, eval_X=Xv, eval_y=yv, callbacks=[lgb.early_stopping(5, verbose=False)])
    assert 0 < ours.best_iteration_ == ref.best_iteration_
    assert ours.n_estimators_ == ref.n_estimators_
    (theirs,) = ref.evals_result_["valid_0"].values()
    (history,) = ours.evals_result_["valid_0"].values()
    np.testing.assert_allclose(history, theirs, rtol=1e-9)
    assert_same_predictions(ours, ref, Xv, kind)


@pytest.mark.parametrize("missing", [0.0, 0.1])
@pytest.mark.parametrize("kind", ["regression", 2, 4])
def test_held_out_score_on_continuous_data(kind, missing):
    for seed in range(2):
        if kind == "regression":
            X, y = make_friedman1(4000, 10, noise=1.0, random_state=seed)
        else:
            X, y = make_classification(4000, 12, n_informative=8, n_classes=kind, flip_y=0.05, random_state=seed)
        X = X.astype(np.float32)
        X[np.random.default_rng(seed).random(X.shape) < missing] = np.nan
        X, Xt, y, yt = train_test_split(X, y, random_state=seed)
        ours, ref = pair(kind)
        assert ours.fit(X, y).score(Xt, yt) == pytest.approx(ref.fit(X, y).score(Xt, yt), abs=1e-6)


def test_same_model_on_any_number_of_threads():
    code = """
import numpy as np, kanok
rng = np.random.default_rng(0)
X = rng.normal(size=(40_000, 5)).astype(np.float32)
X[rng.random(X.shape) < 0.05] = np.nan
y = np.nan_to_num(X[:, 0] * X[:, 1]) + rng.normal(size=len(X))
m = kanok.LGBMRegressor(n_estimators=10, subsample=0.8, subsample_freq=1).fit(X, y)
print(m.predict(X).tobytes().hex()[:4000])
"""
    out = [
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "RAYON_NUM_THREADS": str(n)},
            capture_output=True,
            check=True,
            text=True,
        ).stdout
        for n in (1, 7)
    ]
    assert out[0] == out[1] and len(out[0]) > 1000


def test_labels_of_any_type():
    X, y = dataset(3)
    names = np.array(["cat", "dog", "emu"])
    a = kanok.LGBMClassifier(n_estimators=5).fit(X, y)
    b = kanok.LGBMClassifier(n_estimators=5).fit(X, names[y])
    np.testing.assert_array_equal(b.classes_, names)
    np.testing.assert_array_equal(names[a.predict(X)], b.predict(X))
    assert b.predict_proba(X).shape == (len(X), 3)
    np.testing.assert_allclose(b.predict_proba(X).sum(1), 1, atol=1e-12)
    assert b.score(X, names[y]) > 0.6
    with pytest.raises(ValueError, match="class"):
        b.set_params(early_stopping_round=3).fit(X, names[y], eval_set=[(X, np.full(len(X), "fox"))])


def test_random_state_like_lightgbm():
    X, y = dataset("regression", missing=0.05)
    params = {"n_estimators": 5, "subsample": 0.5, "subsample_freq": 1, "colsample_bytree": 0.5}
    for make in [np.random.RandomState, np.random.default_rng]:
        ours, ref = kanok.LGBMRegressor(random_state=make(4), **params), pair("regression", **params)[1]
        ours.fit(X, y), ref.set_params(random_state=make(4)).fit(X, y)
        assert assert_same_trees(ours, ref, X) > 20


def test_works_with_scikit_learn():
    X, y = dataset("regression", n=500)
    model = kanok.LGBMRegressor(num_leaves=7)
    assert clone(model).get_params() == model.get_params()
    search = GridSearchCV(model, {"num_leaves": [3, 7], "n_estimators": [5]}, cv=2).fit(X, y)
    assert search.best_params_["num_leaves"] in (3, 7)
    X, y = dataset(2, n=500)
    assert GridSearchCV(kanok.LGBMClassifier(), {"n_estimators": [3]}, cv=2).fit(X, y).best_score_ > 0.6


def test_bad_input():
    X, y = dataset("regression", n=100)
    with pytest.raises(NotFittedError):
        kanok.LGBMRegressor().predict(X)
    for params in [
        {"n_estimators": 0},
        {"num_leaves": 1},
        {"max_bin": 1},
        {"subsample": 0.0},
        {"colsample_bytree": 1.5},
        {"reg_lambda": -1.0},
        {"boosting_type": "dart"},
        {"importance_type": "cover"},
        {"random_state": 2**40},
        {"early_stopping_round": 5},  # without eval_set
        {"max_cat_threshold": 0},
        {"cat_smooth": -1.0},
        {"data_sample_strategy": "random"},
        {"data_sample_strategy": "goss", "top_rate": 0.7, "other_rate": 0.4},
        {"data_sample_strategy": "goss", "subsample": 0.5, "subsample_freq": 1},
    ]:
        with pytest.raises(ValueError):
            kanok.LGBMRegressor(**params).fit(X, y)
    with pytest.raises(ValueError, match="infinity"):
        kanok.LGBMRegressor().fit(np.full((3, 1), np.inf), np.arange(3.0))
    for categorical_feature in [[3], [-1], [0.5], "all"]:
        with pytest.raises(ValueError, match="categorical_feature"):
            kanok.LGBMRegressor().fit(X[:, :3], y, categorical_feature=categorical_feature)
    with pytest.raises(ValueError, match="2 classes"):
        kanok.LGBMClassifier().fit(X, np.zeros(len(X)))
    model = kanok.LGBMRegressor(n_estimators=2).fit(X, y)
    assert model.best_iteration_ == 0 and model.evals_result_ == {}
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :2])
