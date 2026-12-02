"""kanok gradient boosting against scikit-learn's.

Without subsampling there is no randomness, so predictions, probabilities,
raw scores and training losses must match scikit-learn's to rounding. One
caveat: two features can split a node equally well (an exact tie, broken
differently), and the models drift apart from there. Ties are common in small
nodes, and for classifiers also in the first stage, whose target (y − prior)
has only two values. The exact tests use settings with large enough leaves
to have no ties on these datasets; defaults are compared loosely. Importances are always compared loosely, since a tie
that splits the samples identically still credits a different feature.
"""

import warnings

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn import ensemble as sk  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import make_classification, make_friedman1  # noqa: E402
from sklearn.model_selection import GridSearchCV, train_test_split  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import NotFittedError  # noqa: E402

SKLEARN_1_9 = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 9)


def reference(cls, **params):
    """scikit-learn's estimator with squared-error trees (its default from 1.9)."""
    if not SKLEARN_1_9:
        params["criterion"] = "squared_error"
    return cls(random_state=0, **params)


@pytest.fixture(scope="module")
def reg_data():
    X, y = make_friedman1(n_samples=1200, noise=1.0, random_state=0)
    return train_test_split(X, y, random_state=0)


def clf_data(n_classes):
    X, y = make_classification(n_samples=1200, n_features=8, n_informative=5, n_classes=n_classes, random_state=0)
    return train_test_split(X, y, random_state=0)


def assert_close_importances(ours, ref):
    assert ours.feature_importances_.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, atol=0.01)


@pytest.mark.parametrize(
    "params",
    [{"min_samples_leaf": 5}, {"learning_rate": 0.3, "n_estimators": 50, "max_depth": 5, "min_samples_leaf": 10}],
)
@pytest.mark.parametrize("weighted", [False, True])
def test_regressor_matches(reg_data, params, weighted):
    X, Xt, y, _ = reg_data
    sw = np.random.RandomState(1).randint(0, 4, len(y)).astype(float) if weighted else None
    ours = kanok.GradientBoostingRegressor(**params).fit(X, y, sample_weight=sw)
    ref = reference(sk.GradientBoostingRegressor, **params).fit(X, y, sample_weight=sw)
    for data in [X, Xt]:
        np.testing.assert_allclose(ours.predict(data), ref.predict(data), rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(ours.train_score_, ref.train_score_, rtol=1e-10)
    assert_close_importances(ours, ref)
    assert ours.n_estimators_ == ref.n_estimators_


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize(
    "params",
    [
        {"max_depth": 1},
        {"max_depth": 3, "min_samples_leaf": 20, "n_estimators": 50},
        {"max_depth": 2, "min_samples_leaf": 20, "n_estimators": 50, "learning_rate": 0.5},
    ],
)
def test_classifier_matches(n_classes, params):
    X, Xt, y, _ = clf_data(n_classes)
    ours = kanok.GradientBoostingClassifier(**params).fit(X, y)
    ref = reference(sk.GradientBoostingClassifier, **params).fit(X, y)
    for data in [X, Xt]:
        np.testing.assert_allclose(ours.decision_function(data), ref.decision_function(data), rtol=1e-9, atol=1e-8)
        np.testing.assert_allclose(ours.predict_proba(data), ref.predict_proba(data), atol=1e-10)
        np.testing.assert_array_equal(ours.predict(data), ref.predict(data))
    np.testing.assert_allclose(ours.train_score_, ref.train_score_, rtol=1e-10)
    assert_close_importances(ours, ref)
    assert ours.estimators_.shape == ref.estimators_.shape


def test_classifier_weighted_and_string_labels():
    X, Xt, y, _ = clf_data(3)
    labels = np.array(["cat", "dog", "emu"])[y]
    sw = np.random.RandomState(2).uniform(0.5, 2.0, len(y))
    params = {"n_estimators": 40, "max_depth": 2, "min_samples_leaf": 20}
    ours = kanok.GradientBoostingClassifier(**params).fit(X, labels, sample_weight=sw)
    ref = reference(sk.GradientBoostingClassifier, **params).fit(X, labels, sample_weight=sw)
    np.testing.assert_array_equal(ours.classes_, ref.classes_)
    np.testing.assert_allclose(ours.predict_proba(Xt), ref.predict_proba(Xt), atol=1e-10)
    np.testing.assert_allclose(ours.train_score_, ref.train_score_, rtol=1e-10)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_default_parameters_agree(reg_data, n_classes):
    # Default leaves can hold 1 sample, where exact ties happen: compare loosely.
    X, Xt, y, yt = reg_data
    ours, ref = kanok.GradientBoostingRegressor().fit(X, y), reference(sk.GradientBoostingRegressor).fit(X, y)
    np.testing.assert_allclose(ours.train_score_, ref.train_score_, rtol=1e-3)
    assert ours.score(Xt, yt) == pytest.approx(ref.score(Xt, yt), abs=0.005)
    X, Xt, y, yt = clf_data(n_classes)
    ours, ref = kanok.GradientBoostingClassifier().fit(X, y), reference(sk.GradientBoostingClassifier).fit(X, y)
    np.testing.assert_allclose(ours.train_score_, ref.train_score_, rtol=1e-3)
    assert np.mean(ours.predict(Xt) == ref.predict(Xt)) > 0.97


def test_subsample_is_statistically_equivalent(reg_data):
    X, Xt, y, yt = reg_data
    params = {"subsample": 0.5, "n_estimators": 200}
    ours = np.mean([kanok.GradientBoostingRegressor(random_state=s, **params).fit(X, y).score(Xt, yt) for s in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ref = np.mean([sk.GradientBoostingRegressor(random_state=s, **params).fit(X, y).score(Xt, yt) for s in range(3)])
    assert ours == pytest.approx(ref, abs=0.01)
    a = kanok.GradientBoostingRegressor(random_state=4, **params).fit(X, y).predict(Xt)
    b = kanok.GradientBoostingRegressor(random_state=4, **params).fit(X, y).predict(Xt)
    np.testing.assert_array_equal(a, b)


def test_interop_and_errors(reg_data):
    X, _, y, _ = reg_data
    model = kanok.GradientBoostingRegressor(n_estimators=30, learning_rate=0.2)
    assert clone(model).get_params() == model.get_params()
    search = GridSearchCV(model, {"max_depth": [1, 3]}, cv=3).fit(X, y)
    assert search.best_params_ == {"max_depth": 3}
    with pytest.raises(NotFittedError):
        kanok.GradientBoostingClassifier().predict(X)
    with pytest.raises(ValueError, match="loss"):
        kanok.GradientBoostingRegressor(loss="huber").fit(X, y)
    with pytest.raises(ValueError, match="subsample"):
        kanok.GradientBoostingRegressor(subsample=0.0).fit(X, y)
    with pytest.raises(ValueError, match="learning_rate"):
        kanok.GradientBoostingRegressor(learning_rate=-0.1).fit(X, y)
    with pytest.raises(ValueError, match="2 classes"):
        kanok.GradientBoostingClassifier().fit(X, np.zeros(len(y)))
    with pytest.raises(ValueError, match="features"):
        kanok.GradientBoostingRegressor(n_estimators=2).fit(X, y).predict(X[:, :3])
