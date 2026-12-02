"""kanok.linear_model against scikit-learn's estimators on the same data."""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn import linear_model as sk  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import make_classification, make_regression  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import ConvergenceWarning, NotFittedError  # noqa: E402


def assert_same_fit(ours, ref, X, atol):
    np.testing.assert_allclose(ours.coef_, ref.coef_, rtol=0, atol=atol)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, rtol=0, atol=atol)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), rtol=0, atol=atol * 10)


@pytest.fixture(scope="module")
def tall():
    return make_regression(n_samples=300, n_features=10, n_informative=6, noise=5.0, random_state=0)


@pytest.fixture(scope="module")
def wide():
    return make_regression(n_samples=30, n_features=80, n_informative=10, noise=1.0, random_state=1)


@pytest.fixture(scope="module")
def binary():
    return make_classification(n_samples=400, n_features=8, n_informative=5, random_state=2)


# ---------------------------------------------------------------- regression


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_linear_regression_matches(tall, fit_intercept):
    X, y = tall
    ours = kanok.LinearRegression(fit_intercept=fit_intercept).fit(X, y)
    ref = sk.LinearRegression(fit_intercept=fit_intercept).fit(X, y)
    assert_same_fit(ours, ref, X, atol=1e-9)
    assert ours.score(X, y) == pytest.approx(ref.score(X, y), abs=1e-12)


def test_linear_regression_collinear_and_wide(tall, wide):
    X, y = tall
    Xd = np.hstack([X, X[:, :2], 2 * X[:, 3:4]])  # duplicated / scaled columns
    assert_same_fit(kanok.LinearRegression().fit(Xd, y), sk.LinearRegression().fit(Xd, y), Xd, atol=1e-8)
    Xw, yw = wide  # n < d: minimum-norm solution
    assert_same_fit(kanok.LinearRegression().fit(Xw, yw), sk.LinearRegression().fit(Xw, yw), Xw, atol=1e-8)


def test_linear_regression_gradient_descent(tall):
    X, y = tall
    X = StandardScaler().fit_transform(X)
    ours = kanok.LinearRegression(solver="gd", tol=1e-9).fit(X, y)
    assert ours.n_iter_ > 0
    assert_same_fit(ours, sk.LinearRegression().fit(X, y), X, atol=1e-6)


@pytest.mark.parametrize("alpha", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_ridge_matches(tall, alpha, fit_intercept):
    X, y = tall
    ours = kanok.Ridge(alpha, fit_intercept=fit_intercept).fit(X, y)
    ref = sk.Ridge(alpha, fit_intercept=fit_intercept, solver="cholesky").fit(X, y)
    assert_same_fit(ours, ref, X, atol=1e-9)


def test_ridge_wide_uses_dual(wide):
    X, y = wide
    assert_same_fit(kanok.Ridge(0.5).fit(X, y), sk.Ridge(0.5, solver="cholesky").fit(X, y), X, atol=1e-9)


def test_ridge_alpha_zero_singular_is_least_squares(tall):
    X, y = tall
    Xd = np.hstack([X, X[:, :1]])
    assert_same_fit(kanok.Ridge(0.0).fit(Xd, y), sk.LinearRegression().fit(Xd, y), Xd, atol=1e-8)


@pytest.mark.parametrize("alpha", [0.05, 0.5, 5.0])
def test_lasso_matches(tall, alpha):
    X, y = tall
    ours = kanok.Lasso(alpha, tol=1e-10, max_iter=100_000).fit(X, y)
    ref = sk.Lasso(alpha, tol=1e-10, max_iter=100_000).fit(X, y)
    assert_same_fit(ours, ref, X, atol=1e-8)
    np.testing.assert_array_equal(ours.coef_ == 0, ref.coef_ == 0)  # same sparsity pattern


def test_lasso_default_tolerance_and_wide(tall, wide):
    X, y = tall
    ours, ref = kanok.Lasso(1.0).fit(X, y), sk.Lasso(1.0).fit(X, y)
    assert_same_fit(ours, ref, X, atol=1e-6)
    assert ours.n_iter_ == ref.n_iter_
    Xw, yw = wide
    ours = kanok.Lasso(0.5, tol=1e-10, max_iter=100_000).fit(Xw, yw)
    ref = sk.Lasso(0.5, tol=1e-10, max_iter=100_000).fit(Xw, yw)
    assert_same_fit(ours, ref, Xw, atol=1e-7)


def test_lasso_warns_when_not_converged(tall):
    X, y = tall
    with pytest.warns(ConvergenceWarning):
        kanok.Lasso(0.01, max_iter=1, tol=0.0).fit(X, y)


# ------------------------------------------------------------ classification


@pytest.mark.parametrize("C", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_logistic_matches(binary, C, fit_intercept):
    X, y = binary
    ours = kanok.LogisticRegression(C, fit_intercept=fit_intercept, tol=1e-10).fit(X, y)
    ref = sk.LogisticRegression(C=C, fit_intercept=fit_intercept, tol=1e-10, max_iter=10_000).fit(X, y)
    # scikit-learn's L-BFGS stops a little short of the optimum Newton reaches.
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=1e-6)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-6)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))
    assert ours.coef_.shape == (1, X.shape[1]) and ours.intercept_.shape == (1,)


def test_logistic_string_labels_and_gd(binary):
    X, y = binary
    labels = np.where(y == 1, "spam", "ham")
    ours = kanok.LogisticRegression(tol=1e-10).fit(X, labels)
    ref = sk.LogisticRegression(tol=1e-10, max_iter=10_000).fit(X, labels)
    np.testing.assert_array_equal(ours.classes_, ref.classes_)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))
    assert ours.score(X, labels) == pytest.approx(ref.score(X, labels))

    gd = kanok.LogisticRegression(solver="gd", max_iter=100_000, tol=1e-8).fit(X, y)
    np.testing.assert_allclose(gd.coef_, ref.coef_, atol=1e-5)


def test_logistic_rejects_multiclass():
    X, y = make_classification(n_samples=60, n_features=6, n_informative=3, n_classes=3, random_state=0)
    with pytest.raises(ValueError, match="2 classes"):
        kanok.LogisticRegression().fit(X, y)


# ------------------------------------------------------ scikit-learn interop


def test_params_clone_and_repr():
    model = kanok.Lasso(0.3, max_iter=50)
    assert model.get_params() == {"alpha": 0.3, "fit_intercept": True, "max_iter": 50, "tol": 1e-4}
    assert repr(model) == "Lasso(alpha=0.3, max_iter=50)"
    copy = clone(model)
    assert copy is not model and copy.get_params() == model.get_params()
    assert model.set_params(alpha=2.0) is model and model.alpha == 2.0
    with pytest.raises(ValueError, match="Invalid parameter"):
        model.set_params(nope=1)


def test_grid_search_and_pipeline(tall, binary):
    X, y = tall
    search = GridSearchCV(kanok.Ridge(), {"alpha": [0.1, 1.0, 10.0]}, cv=3).fit(X, y)
    assert search.best_params_["alpha"] in {0.1, 1.0, 10.0}
    pipe = make_pipeline(StandardScaler(), kanok.Lasso(0.5)).fit(X, y)
    assert pipe.score(X, y) > 0.9
    Xc, yc = binary
    search = GridSearchCV(kanok.LogisticRegression(), {"C": [0.1, 1.0]}, cv=3).fit(Xc, yc)
    assert search.best_score_ > 0.7


# ------------------------------------------------------------------ errors


def test_errors(tall):
    X, y = tall
    with pytest.raises(NotFittedError):
        kanok.Ridge().predict(X)
    with pytest.raises(ValueError, match="NaN"):
        kanok.LinearRegression().fit(np.where(X > 2, np.nan, X), y)
    with pytest.raises(ValueError, match="samples"):
        kanok.Ridge().fit(X, y[:-1])
    with pytest.raises(ValueError, match="alpha"):
        kanok.Lasso(-1.0).fit(X, y)
    with pytest.raises(ValueError, match="solver"):
        kanok.LinearRegression(solver="magic").fit(X, y)
    with pytest.raises(ValueError, match="1-D"):
        kanok.Ridge().fit(X, np.c_[y, y])
    model = kanok.Ridge().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :3])
