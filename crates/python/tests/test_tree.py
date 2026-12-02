"""kanok.tree against scikit-learn's decision trees on the same data.

scikit-learn visits features in random order and keeps the first of exactly
tied splits; kanok takes the lowest feature index. The exact comparisons use
settings where no node has a tie (checked when the tests were written), so
the trees must agree node by node.
"""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn import tree as sk  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import make_classification, make_regression  # noqa: E402
from sklearn.model_selection import GridSearchCV, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import NotFittedError  # noqa: E402

STRUCTURE = ["feature", "threshold", "children_left", "children_right", "n_node_samples"]


def assert_same_tree(ours, ref, X, atol=0.0):
    a, b = ours.tree_, ref.tree_
    assert a.node_count == b.node_count
    for name in STRUCTURE:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
    np.testing.assert_allclose(a.weighted_n_node_samples, b.weighted_n_node_samples, rtol=1e-12)
    np.testing.assert_allclose(a.value, b.value, rtol=1e-12, atol=atol)
    np.testing.assert_allclose(a.impurity, b.impurity, rtol=1e-9, atol=1e-9 * b.impurity.max())
    np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-12)
    np.testing.assert_array_equal(ours.apply(X), ref.apply(X))
    assert ours.get_depth() == ref.get_depth() and ours.get_n_leaves() == ref.get_n_leaves()


@pytest.fixture(scope="module")
def clf_data():
    X, y = make_classification(n_samples=2000, n_features=8, n_informative=5, n_classes=3, random_state=1)
    return train_test_split(X, y, random_state=0)


@pytest.fixture(scope="module")
def reg_data():
    X, y = make_regression(n_samples=2000, n_features=8, noise=5.0, random_state=1)
    return train_test_split(X, y, random_state=0)


@pytest.fixture(scope="module")
def weights():
    return np.random.RandomState(0).randint(0, 4, 1500).astype(float)  # includes zeros


# ------------------------------------------------------------ classification


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("params", [{"max_depth": 4}, {"max_depth": 5, "min_impurity_decrease": 0.01}])
@pytest.mark.parametrize("weighted", [False, True])
def test_classifier_matches(clf_data, weights, criterion, params, weighted):
    X, Xt, y, _ = clf_data
    sw = weights if weighted else None
    ours = kanok.DecisionTreeClassifier(criterion=criterion, **params).fit(X, y, sample_weight=sw)
    ref = sk.DecisionTreeClassifier(criterion=criterion, random_state=0, **params).fit(X, y, sample_weight=sw)
    assert_same_tree(ours, ref, X)
    np.testing.assert_allclose(ours.predict_proba(Xt), ref.predict_proba(Xt), rtol=1e-12)
    np.testing.assert_array_equal(ours.predict(Xt), ref.predict(Xt))


def test_classifier_min_samples_leaf(clf_data, weights):
    X, _, y, _ = clf_data
    params = {"max_depth": 5, "min_samples_leaf": 15}
    ours = kanok.DecisionTreeClassifier(**params).fit(X, y, sample_weight=weights)
    ref = sk.DecisionTreeClassifier(random_state=0, **params).fit(X, y, sample_weight=weights)
    assert_same_tree(ours, ref, X)


def test_full_depth_classifier(clf_data):
    X, Xt, y, yt = clf_data
    ours = kanok.DecisionTreeClassifier().fit(X, y)
    ref = sk.DecisionTreeClassifier(random_state=0).fit(X, y)
    np.testing.assert_array_equal(ours.predict(X), y)  # pure leaves
    assert ours.get_depth() == pytest.approx(ref.get_depth(), abs=2)
    # Tied splits may differ deep in the tree; accuracy must not.
    assert ours.score(Xt, yt) == pytest.approx(ref.score(Xt, yt), abs=0.03)


def test_string_labels_and_log_loss_alias():
    X, y = make_classification(n_samples=300, n_features=5, random_state=3)
    labels = np.where(y == 1, "spam", "ham")
    ours = kanok.DecisionTreeClassifier(criterion="log_loss", max_depth=3).fit(X, labels)
    ref = sk.DecisionTreeClassifier(criterion="log_loss", max_depth=3, random_state=0).fit(X, labels)
    np.testing.assert_array_equal(ours.classes_, ref.classes_)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))
    assert ours.score(X, labels) == ref.score(X, labels)
    assert ours.predict_log_proba(X).shape == (300, 2)


# ---------------------------------------------------------------- regression


@pytest.mark.parametrize(
    "params",
    [{"max_depth": 5}, {"max_depth": 8, "min_samples_leaf": 5}, {"min_samples_leaf": 20}, {"max_depth": 6, "min_impurity_decrease": 1.0}],
)
def test_regressor_matches(reg_data, params):
    X, Xt, y, _ = reg_data
    ours = kanok.DecisionTreeRegressor(**params).fit(X, y)
    ref = sk.DecisionTreeRegressor(random_state=0, **params).fit(X, y)
    assert_same_tree(ours, ref, X, atol=1e-9)
    np.testing.assert_allclose(ours.predict(Xt), ref.predict(Xt), rtol=1e-12, atol=1e-9)
    assert ours.score(Xt, ref.predict(Xt)) == pytest.approx(1.0)


def test_regressor_weighted(reg_data, weights):
    X, Xt, y, yt = reg_data
    params = {"max_depth": 8, "min_samples_leaf": 8}
    ours = kanok.DecisionTreeRegressor(**params).fit(X, y, sample_weight=weights)
    ref = sk.DecisionTreeRegressor(random_state=0, **params).fit(X, y, sample_weight=weights)
    assert_same_tree(ours, ref, X, atol=1e-9)
    assert ours.score(Xt, yt, sample_weight=np.arange(len(yt))) == pytest.approx(
        ref.score(Xt, yt, sample_weight=np.arange(len(yt))), abs=1e-12
    )


def test_full_depth_regressor_and_fractions(reg_data):
    X, Xt, y, yt = reg_data
    ours = kanok.DecisionTreeRegressor().fit(X, y)
    np.testing.assert_allclose(ours.predict(X), y)  # one sample per leaf
    ref = sk.DecisionTreeRegressor(random_state=0).fit(X, y)
    assert ours.score(Xt, yt) == pytest.approx(ref.score(Xt, yt), abs=0.05)
    # Fractions resolve like scikit-learn's: ceil(fraction * n_samples).
    params = {"min_samples_leaf": 0.01, "min_samples_split": 0.05, "max_depth": 10}
    assert_same_tree(
        kanok.DecisionTreeRegressor(**params).fit(X, y),
        sk.DecisionTreeRegressor(random_state=0, **params).fit(X, y),
        X,
        atol=1e-9,
    )


def test_max_features_is_seeded(reg_data):
    X, Xt, y, yt = reg_data
    fit = lambda seed: kanok.DecisionTreeRegressor(max_features="sqrt", random_state=seed).fit(X, y)  # noqa: E731
    np.testing.assert_array_equal(fit(1).predict(Xt), fit(1).predict(Xt))
    assert not np.array_equal(fit(1).predict(Xt), fit(2).predict(Xt))
    assert fit(1).max_features_ == 2
    np.random.seed(0)
    a = kanok.DecisionTreeRegressor(max_features=0.5).fit(X, y).predict(Xt)
    np.random.seed(0)
    b = kanok.DecisionTreeRegressor(max_features=0.5).fit(X, y).predict(Xt)
    np.testing.assert_array_equal(a, b)  # random_state=None follows np.random.seed


# ------------------------------------------------------ scikit-learn interop


def test_params_clone_grid_search_pipeline(clf_data, reg_data):
    model = kanok.DecisionTreeClassifier(max_depth=3, criterion="entropy")
    assert repr(model) == "DecisionTreeClassifier(criterion='entropy', max_depth=3)"
    assert clone(model).get_params() == model.get_params()
    X, _, y, _ = clf_data
    search = GridSearchCV(kanok.DecisionTreeClassifier(), {"max_depth": [2, 4, 6]}, cv=3).fit(X, y)
    assert search.best_score_ > 0.6
    Xr, _, yr, _ = reg_data
    pipe = make_pipeline(StandardScaler(), kanok.DecisionTreeRegressor(max_depth=6)).fit(Xr, yr)
    assert pipe.score(Xr, yr) > 0.8


def test_tree_structure_is_read_only(clf_data):
    X, _, y, _ = clf_data
    t = kanok.DecisionTreeClassifier(max_depth=2).fit(X, y).tree_
    assert t.value.shape == (t.node_count, 1, 3)
    leaves = t.children_left == -1
    assert np.all(t.feature[leaves] == -2) and np.all(t.feature[~leaves] >= 0)
    assert np.all(t.threshold[leaves] == -2.0)
    with pytest.raises(ValueError):
        t.threshold[0] = 0.0


# ------------------------------------------------------------------ errors


def test_errors(reg_data):
    X, _, y, _ = reg_data
    with pytest.raises(NotFittedError):
        kanok.DecisionTreeRegressor().predict(X)
    with pytest.raises(NotFittedError):
        _ = kanok.DecisionTreeClassifier().feature_importances_
    with pytest.raises(ValueError, match="NaN"):
        kanok.DecisionTreeRegressor().fit(np.where(X > 2, np.nan, X), y)
    with pytest.raises(ValueError, match="samples"):
        kanok.DecisionTreeRegressor().fit(X, y[:-1])
    with pytest.raises(ValueError, match="max_depth"):
        kanok.DecisionTreeRegressor(max_depth=0).fit(X, y)
    with pytest.raises(ValueError, match="min_samples_leaf"):
        kanok.DecisionTreeRegressor(min_samples_leaf=0).fit(X, y)
    with pytest.raises(ValueError, match="max_features"):
        kanok.DecisionTreeRegressor(max_features=99).fit(X, y)
    with pytest.raises(ValueError, match="criterion"):
        kanok.DecisionTreeRegressor(criterion="absolute_error").fit(X, y)
    with pytest.raises(ValueError, match="criterion"):
        kanok.DecisionTreeClassifier(criterion="mse").fit(X, y > 0)
    with pytest.raises(ValueError, match="sample_weight"):
        kanok.DecisionTreeRegressor().fit(X, y, sample_weight=-np.ones(len(y)))
    model = kanok.DecisionTreeRegressor(max_depth=2).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :3])
