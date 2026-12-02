"""kanok random forests against scikit-learn's.

Bootstrap draws and feature sampling use different random streams, so single
fits differ; the checks are deterministic special cases (no randomness) and
held-out scores averaged over seeds.
"""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn import ensemble as sk  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import make_classification, make_friedman1  # noqa: E402
from sklearn.model_selection import GridSearchCV, train_test_split  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import NotFittedError  # noqa: E402

SEEDS = [0, 1, 2]


@pytest.fixture(scope="module")
def clf_data():
    X, y = make_classification(
        n_samples=3000, n_features=12, n_informative=6, n_redundant=2, n_classes=3, random_state=4
    )
    return train_test_split(X, y, random_state=0)


@pytest.fixture(scope="module")
def reg_data():
    X, y = make_friedman1(n_samples=3000, n_features=10, noise=1.0, random_state=4)
    return train_test_split(X, y, random_state=0)


def mean_score(cls, X, y, Xt, yt, **params):
    return np.mean([cls(random_state=s, **params).fit(X, y).score(Xt, yt) for s in SEEDS])


def test_classifier_accuracy_matches_sklearn(clf_data):
    X, Xt, y, yt = clf_data
    ours = mean_score(kanok.RandomForestClassifier, X, y, Xt, yt, n_estimators=100)
    ref = mean_score(sk.RandomForestClassifier, X, y, Xt, yt, n_estimators=100)
    assert ours == pytest.approx(ref, abs=0.02)


@pytest.mark.parametrize("params", [{}, {"max_depth": 6, "min_samples_leaf": 5, "max_samples": 0.5}])
def test_regressor_r2_matches_sklearn(reg_data, params):
    X, Xt, y, yt = reg_data
    ours = mean_score(kanok.RandomForestRegressor, X, y, Xt, yt, n_estimators=100, **params)
    ref = mean_score(sk.RandomForestRegressor, X, y, Xt, yt, n_estimators=100, **params)
    assert ours == pytest.approx(ref, abs=0.02)


def test_without_randomness_every_tree_is_the_decision_tree(reg_data, clf_data):
    X, Xt, y, _ = reg_data
    params = {"bootstrap": False, "max_features": None, "max_depth": 5}
    ours = kanok.RandomForestRegressor(n_estimators=3, **params).fit(X, y)
    ref = sk.RandomForestRegressor(n_estimators=3, random_state=0, **params).fit(X, y)
    np.testing.assert_allclose(ours.predict(Xt), ref.predict(Xt), rtol=1e-12)
    np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-12)

    X, Xt, y, _ = clf_data
    params = {"bootstrap": False, "max_features": None, "max_depth": 4}
    ours = kanok.RandomForestClassifier(n_estimators=2, **params).fit(X, y)
    ref = sk.RandomForestClassifier(n_estimators=2, random_state=0, **params).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(Xt), ref.predict_proba(Xt), rtol=1e-12)
    tree = kanok.DecisionTreeClassifier(max_depth=4).fit(X, y)
    np.testing.assert_array_equal(ours.estimators_[1].tree_.threshold, tree.tree_.threshold)


def test_importances_agree_with_sklearn(reg_data):
    X, _, y, _ = reg_data
    ours = kanok.RandomForestRegressor(n_estimators=200, random_state=0).fit(X, y).feature_importances_
    ref = sk.RandomForestRegressor(n_estimators=200, random_state=0).fit(X, y).feature_importances_
    assert ours.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(ours, ref, atol=0.02)
    # make_friedman1: only the first 5 features matter.
    assert ours[:5].min() > ours[5:].max()


def test_seeding_and_probabilities(clf_data):
    X, Xt, y, _ = clf_data
    a = kanok.RandomForestClassifier(n_estimators=20, random_state=3).fit(X, y).predict_proba(Xt)
    b = kanok.RandomForestClassifier(n_estimators=20, random_state=3).fit(X, y).predict_proba(Xt)
    c = kanok.RandomForestClassifier(n_estimators=20, random_state=4).fit(X, y).predict_proba(Xt)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.testing.assert_allclose(a.sum(axis=1), 1.0)
    np.random.seed(5)
    d = kanok.RandomForestClassifier(n_estimators=5).fit(X, y).predict_proba(Xt)
    np.random.seed(5)
    e = kanok.RandomForestClassifier(n_estimators=5).fit(X, y).predict_proba(Xt)
    np.testing.assert_array_equal(d, e)


def test_sample_weight_and_string_labels(clf_data):
    X, Xt, y, yt = clf_data
    labels = np.array(["a", "b", "c"])[y]
    w = np.where(y == 2, 0.0, 1.0)  # class "c" never drawn
    model = kanok.RandomForestClassifier(n_estimators=30, random_state=0).fit(X, labels, sample_weight=w)
    assert list(model.classes_) == ["a", "b", "c"]
    assert model.predict_proba(Xt)[:, 2].max() == 0.0
    assert "c" not in set(model.predict(Xt))


def test_interop_and_errors(reg_data):
    X, _, y, _ = reg_data
    model = kanok.RandomForestRegressor(50, max_depth=4)
    assert repr(model) == "RandomForestRegressor(max_depth=4, n_estimators=50)"
    assert clone(model).get_params() == model.get_params()
    search = GridSearchCV(kanok.RandomForestRegressor(20, random_state=0), {"max_depth": [3, 6]}, cv=3).fit(X, y)
    assert search.best_params_ == {"max_depth": 6}
    fitted = kanok.RandomForestRegressor(5, random_state=0).fit(X, y)
    assert len(fitted.estimators_) == 5
    with pytest.raises(NotFittedError):
        kanok.RandomForestRegressor().predict(X)
    with pytest.raises(ValueError, match="n_estimators"):
        kanok.RandomForestRegressor(0).fit(X, y)
    with pytest.raises(ValueError, match="max_samples"):
        kanok.RandomForestRegressor(bootstrap=False, max_samples=10).fit(X, y)
    with pytest.raises(ValueError, match="max_samples"):
        kanok.RandomForestRegressor(max_samples=1.5).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        fitted.predict(X[:, :3])
