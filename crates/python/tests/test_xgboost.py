"""kanok's XGBoost against the xgboost library (``tree_method="hist"``).

Features with at most ``max_bin`` distinct values get the same bins in both libraries, so the trees
must agree node by node. Two splits can be exactly as good (two features that divide a small node
the same way); rounding then decides, so a differing split must have the same gain, and the exact
tests use nodes large enough to make that rare. XGBoost also calls a node's missing values "left"
by rounding alone when it has none, so default directions are compared only where rows are missing.

With more distinct values XGBoost's bins come from an approximate sketch and kanok's from exact
quantiles; there the held-out scores are compared.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

xgb = pytest.importorskip("xgboost")
sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import make_classification, make_friedman1  # noqa: E402
from sklearn.model_selection import GridSearchCV, train_test_split  # noqa: E402

import kanok  # noqa: E402
from kanok._base import NotFittedError  # noqa: E402


def features(n, d, levels, missing, rng):
    """``levels`` distinct values per feature, some of them missing."""
    X = rng.integers(0, levels, size=(n, d)).astype(np.float32) / levels
    full = X.copy()
    X[rng.random(X.shape) < missing] = np.nan
    return X, full


def dataset(kind, n=3000, d=6, levels=64, missing=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X, full = features(n, d, levels, missing, rng)
    score = np.sin(4 * full[:, 0]) + 2 * full[:, 1] * full[:, 2] + full[:, 3] + 0.3 * rng.normal(size=n)
    if kind == "regression":
        return X, score
    return X, np.digitize(score, np.quantile(score, np.arange(1, kind) / kind))


def pair(kind, **params):
    """kanok's and XGBoost's estimator with the same parameters."""
    ours, ref = (
        (kanok.XGBRegressor, xgb.XGBRegressor)
        if kind == "regression"
        else (kanok.XGBClassifier, xgb.XGBClassifier)
    )
    return ours(**params), ref(tree_method="hist", n_jobs=1, **params)


def reference_trees(ref):
    """XGBoost's trees, as lists of nodes."""
    learner = json.loads(ref.get_booster().save_raw("json"))["learner"]
    return learner["gradient_booster"]["model"]["trees"]


def assert_same_trees(ours, ref, X, gain_tol=1e-4, leaf_tol=1e-5):
    """Walks both models' trees together; returns the number of splits compared."""
    theirs = reference_trees(ref)
    assert ours._model.n_trees == len(theirs)
    compared = 0
    for t, b in enumerate(theirs):
        a = ours._model.tree(t)
        todo = [(0, 0, np.arange(len(X)))]
        while todo:
            i, j, rows = todo.pop()
            left_a, left_b = a["left"][i], b["left_children"][j]
            assert a["cover"][i] == pytest.approx(b["sum_hessian"][j], rel=1e-4, abs=1e-4), (t, i)
            if left_b < 0:
                assert left_a < 0, (t, i)
                assert a["value"][i] == pytest.approx(b["split_conditions"][j], rel=1e-3, abs=leaf_tol), (t, i)
                continue
            assert left_a >= 0, (t, i)
            gain = b["loss_changes"][j]
            assert a["gain"][i] == pytest.approx(gain, rel=gain_tol, abs=1e-3), (t, i)
            column = X[rows, a["feature"][i]]
            same = a["feature"][i] == b["split_indices"][j]
            same = same and a["threshold"][i] == pytest.approx(b["split_conditions"][j], rel=1e-6)
            assert same, (t, i, a["feature"][i], b["split_indices"][j], a["gain"][i], gain)
            missing = np.isnan(column)
            if missing.any():
                assert a["default_left"][i] == b["default_left"][j], (t, i)
            compared += 1
            goes = np.where(missing, a["default_left"][i], column < a["threshold"][i]).astype(bool)
            todo.append((left_a, left_b, rows[goes]))
            todo.append((left_a + 1, b["right_children"][j], rows[~goes]))
    return compared


PARAMS = [
    {"min_child_weight": 20, "max_depth": 4},
    {"min_child_weight": 40, "max_depth": 6, "learning_rate": 0.1, "reg_lambda": 5.0},
    {"min_child_weight": 20, "max_depth": 3, "reg_alpha": 3.0, "reg_lambda": 0.0},
    {"min_child_weight": 10, "max_depth": 5, "gamma": 4.0, "max_bin": 64},
]


@pytest.mark.parametrize("kind", ["regression", 2, 3])
@pytest.mark.parametrize("missing", [0.0, 0.15])
@pytest.mark.parametrize("params", PARAMS)
def test_same_trees(kind, missing, params):
    X, y = dataset(kind, missing=missing)
    if kind != "regression":
        params = {**params, "min_child_weight": params["min_child_weight"] / 4}
    ours, ref = pair(kind, n_estimators=8, **params)
    ours.fit(X, y), ref.fit(X, y)
    assert assert_same_trees(ours, ref, X) > 20
    new, _ = dataset(kind, missing=missing, seed=1)
    for data in [X, new]:
        if kind == "regression":
            np.testing.assert_allclose(ours.predict(data), ref.predict(data), rtol=1e-4, atol=1e-5)
        else:
            np.testing.assert_allclose(ours.predict_proba(data), ref.predict_proba(data), atol=1e-5)


@pytest.mark.parametrize("kind", ["regression", 2, 3])
def test_same_trees_with_weights(kind):
    X, y = dataset(kind, missing=0.1)
    w = np.random.default_rng(3).uniform(0.2, 3.0, len(y))
    ours, ref = pair(kind, n_estimators=6, max_depth=4, min_child_weight=15)
    ours.fit(X, y, sample_weight=w), ref.fit(X, y, sample_weight=w)
    assert assert_same_trees(ours, ref, X) > 20


@pytest.mark.parametrize("kind", ["regression", 2])
def test_same_base_score(kind):
    X, y = dataset(kind)
    for base in [None, 0.3]:
        ours, ref = pair(kind, n_estimators=3, max_depth=2, min_child_weight=20, base_score=base)
        ours.fit(X, y), ref.fit(X, y)
        assert assert_same_trees(ours, ref, X) > 5


def test_a_constant_feature_is_never_used():
    X, y = dataset("regression")
    X[:, 2] = 7.0
    ours, ref = pair("regression", n_estimators=5, max_depth=4, min_child_weight=20)
    ours.fit(X, y), ref.fit(X, y)
    assert assert_same_trees(ours, ref, X) > 20
    assert ours.feature_importances_[2] == 0
    np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-4)


@pytest.mark.parametrize("kind", ["regression", 2, 3])
def test_early_stopping_stops_at_the_same_round(kind):
    X, y = dataset(kind)
    Xv, yv = dataset(kind, n=800, seed=5)
    ours, ref = pair(
        kind, n_estimators=400, learning_rate=0.4, max_depth=4, min_child_weight=10, early_stopping_rounds=5
    )
    ours.fit(X, y, eval_set=[(Xv, yv)])
    ref.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    assert ours.best_iteration_ == ref.best_iteration
    (history,) = ref.evals_result()["validation_0"].values()
    np.testing.assert_allclose(ours.evals_result_, history, rtol=1e-4)
    np.testing.assert_allclose(np.ravel(ours.predict(Xv)), np.ravel(ref.predict(Xv)), atol=2e-3)


@pytest.mark.parametrize("missing", [0.0, 0.1])
@pytest.mark.parametrize("kind", ["regression", 2, 4])
def test_held_out_score_on_continuous_data(kind, missing):
    ours_scores, ref_scores = [], []
    for seed in range(3):
        if kind == "regression":
            X, y = make_friedman1(4000, 10, noise=1.0, random_state=seed)
        else:
            X, y = make_classification(
                4000, 12, n_informative=8, n_classes=kind, flip_y=0.05, random_state=seed
            )
        X[np.random.default_rng(seed).random(X.shape) < missing] = np.nan
        X, Xt, y, yt = train_test_split(X, y, random_state=seed)
        ours, ref = pair(kind)
        ours_scores.append(ours.fit(X, y).score(Xt, yt))
        ref_scores.append(ref.fit(X, y).score(Xt, yt))
    assert np.mean(ours_scores) >= np.mean(ref_scores) - 0.01


def test_sampling_scores_like_xgboost():
    ours_scores, ref_scores = [], []
    for seed in range(3):
        X, y = make_friedman1(4000, 10, noise=1.0, random_state=seed)
        X, Xt, y, yt = train_test_split(X, y, random_state=seed)
        ours, ref = pair("regression", subsample=0.6, colsample_bytree=0.6, random_state=seed)
        ours_scores.append(ours.fit(X, y).score(Xt, yt))
        ref_scores.append(ref.fit(X, y).score(Xt, yt))
    assert np.mean(ours_scores) >= np.mean(ref_scores) - 0.01


def test_same_model_on_any_number_of_threads():
    code = """
import numpy as np, kanok
rng = np.random.default_rng(0)
X = rng.normal(size=(40_000, 5)).astype(np.float32)
X[rng.random(X.shape) < 0.05] = np.nan
y = np.nan_to_num(X[:, 0] * X[:, 1]) + rng.normal(size=len(X))
m = kanok.XGBRegressor(n_estimators=10).fit(X, y)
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


def test_custom_missing_value():
    X, y = dataset("regression", missing=0.1)
    marked = np.where(np.isnan(X), -999.0, X)
    a = kanok.XGBRegressor(n_estimators=5).fit(X, y)
    b = kanok.XGBRegressor(n_estimators=5, missing=-999.0).fit(marked, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(marked))


def test_labels_of_any_type():
    X, y = dataset(3)
    names = np.array(["cat", "dog", "emu"])
    a = kanok.XGBClassifier(n_estimators=5).fit(X, y)
    b = kanok.XGBClassifier(n_estimators=5).fit(X, names[y])
    np.testing.assert_array_equal(b.classes_, names)
    np.testing.assert_array_equal(names[a.predict(X)], b.predict(X))
    assert b.predict_proba(X).shape == (len(X), 3)
    np.testing.assert_allclose(b.predict_proba(X).sum(1), 1, atol=1e-5)
    assert b.score(X, names[y]) > 0.6
    with pytest.raises(ValueError, match="class"):
        b.set_params(early_stopping_rounds=3).fit(X, names[y], eval_set=[(X, np.full(len(X), "fox"))])


def test_works_with_scikit_learn():
    X, y = dataset("regression", n=500)
    model = kanok.XGBRegressor(max_depth=3)
    assert clone(model).get_params() == model.get_params()
    search = GridSearchCV(model, {"max_depth": [2, 4], "n_estimators": [5]}, cv=2).fit(X, y)
    assert search.best_params_["max_depth"] in (2, 4)
    X, y = dataset(2, n=500)
    assert GridSearchCV(kanok.XGBClassifier(), {"n_estimators": [3]}, cv=2).fit(X, y).best_score_ > 0.6


def test_bad_input():
    X, y = dataset("regression", n=100)
    with pytest.raises(NotFittedError):
        kanok.XGBRegressor().predict(X)
    for params in [
        {"n_estimators": 0},
        {"max_depth": 0},
        {"max_bin": 1},
        {"subsample": 0.0},
        {"colsample_bytree": 1.5},
        {"reg_lambda": -1.0},
        {"base_score": float("inf")},
        {"early_stopping_rounds": 5},  # without eval_set
    ]:
        with pytest.raises(ValueError):
            kanok.XGBRegressor(**params).fit(X, y)
    with pytest.raises(ValueError, match="infinity"):
        kanok.XGBRegressor().fit(np.full((3, 1), np.inf), np.arange(3.0))
    with pytest.raises(ValueError, match="2 classes"):
        kanok.XGBClassifier().fit(X, np.zeros(len(X)))
    model = kanok.XGBRegressor(n_estimators=2).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :2])
    with pytest.raises(AttributeError):
        model.best_iteration_  # noqa: B018 (only with an evaluation set)
