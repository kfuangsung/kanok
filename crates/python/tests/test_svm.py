"""kanok.SVC and kanok.SVR against the optimality conditions and scikit-learn (libsvm).

libsvm stores kernel values as float32, so at a tight ``tol`` its solution
still violates the optimality conditions by 1e-7 to 1e-5 in float64. The main
check is therefore independent of it: the dual solution must be feasible,
satisfy the conditions to ``tol`` and close the duality gap, recomputed here
with NumPy. Agreement with scikit-learn is checked as tightly as its own
precision allows.
"""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn import svm as sk  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import make_classification, make_friedman1  # noqa: E402
from sklearn.metrics.pairwise import pairwise_kernels  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import ConvergenceWarning, NotFittedError  # noqa: E402

TOL = 1e-9
KERNELS = {
    "linear": {"kernel": "linear"},
    "rbf": {"kernel": "rbf"},
    "poly": {"kernel": "poly", "coef0": 0.5},
    "sigmoid": {"kernel": "sigmoid", "gamma": 0.01},
}
# Agreement with libsvm's float32 solution (observed: 2e-4 linear, 1e-5 poly, 1e-6 others).
ATOL = {"linear": 1e-3, "rbf": 1e-4, "poly": 1e-4, "sigmoid": 1e-4}


def kernel_matrix(params, A, B, X):
    gamma = params.get("gamma", 1.0 / (X.shape[1] * X.var()))
    kw = {
        "linear": {},
        "rbf": {"gamma": gamma},
        "poly": {"gamma": gamma, "coef0": params.get("coef0", 0.0), "degree": 3},
        "sigmoid": {"gamma": gamma, "coef0": params.get("coef0", 0.0)},
    }[params["kernel"]]
    return pairwise_kernels(A, B, metric=params["kernel"], **kw)


def data(n_classes, n=400):
    return make_classification(
        n, 6, n_informative=4, n_classes=n_classes, n_clusters_per_class=1, flip_y=0.1, random_state=0
    )


def weights(n):
    return np.random.RandomState(1).randint(0, 4, n).astype(float)  # includes zeros


@pytest.mark.parametrize("n", [400, 2500])  # the larger one shrinks repeatedly
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", KERNELS)
def test_solution_is_optimal(name, weighted, n):
    X, y = data(2, n)
    params, sw = KERNELS[name], weights(len(y)) if weighted else np.ones(len(y))
    m = kanok.SVC(C=2.0, tol=TOL, **params).fit(X, y, sample_weight=sw)
    np.testing.assert_array_equal(X[m.support_], m.support_vectors_)

    s, C = np.where(y == 1, 1.0, -1.0), 2.0 * sw
    beta = np.zeros(len(y))
    beta[m.support_] = m.dual_coef_[0]
    lo, hi = np.where(s > 0, 0.0, -C), np.where(s > 0, C, 0.0)
    assert np.all((beta >= lo) & (beta <= hi)) and abs(beta.sum()) < 1e-11  # feasible
    K = kernel_matrix(params, X, X, X)
    F = K @ beta - s
    assert (-F[beta < hi]).max() + F[beta > lo].max() < 2 * TOL  # KKT

    f = K @ beta + m.intercept_[0]
    np.testing.assert_allclose(m.decision_function(X), f, atol=1e-9)
    if name != "sigmoid":  # not positive semidefinite: no strong duality
        quad = beta @ K @ beta
        primal = 0.5 * quad + C @ np.maximum(0.0, 1.0 - s * f)
        dual = s @ beta - 0.5 * quad
        assert -1e-12 < (primal - dual) / primal < 1e-8
        # At least as good as scikit-learn's solution of the same problem.
        ref = sk.SVC(C=2.0, tol=TOL, **params).fit(X, y, sample_weight=sw)
        # With zero weights, scikit-learn's support_ counts only the other rows.
        ref_beta = np.zeros(len(y))
        ref_beta[np.flatnonzero(sw > 0)[ref.support_]] = ref.dual_coef_[0]
        assert dual >= s @ ref_beta - 0.5 * ref_beta @ K @ ref_beta - 1e-9 * abs(dual)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("name", KERNELS)
def test_matches_sklearn(name, n_classes, weighted):
    X, y = data(n_classes)
    sw = weights(len(y)) if weighted else None
    params = {"C": 2.0, "tol": TOL, **KERNELS[name]}
    for shape in ("ovr", "ovo"):
        ours = kanok.SVC(decision_function_shape=shape, **params).fit(X, y, sample_weight=sw)
        ref = sk.SVC(decision_function_shape=shape, **params).fit(X, y, sample_weight=sw)
        np.testing.assert_allclose(ours.decision_function(X), ref.decision_function(X), atol=ATOL[name])
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=ATOL[name])
    # Points closer to the boundary than the two solutions differ could flip.
    clear = np.abs(ref.decision_function(X).reshape(len(X), -1)).min(axis=1) > ATOL[name]
    np.testing.assert_array_equal(ours.predict(X)[clear], ref.predict(X)[clear])
    assert ours.intercept_.shape == ref.intercept_.shape and ours.dual_coef_.ndim == 2
    if name == "linear":
        np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-3)
    if name == "rbf" and not weighted:  # the dual solution is unique
        np.testing.assert_array_equal(ours.n_support_, ref.n_support_)
        np.testing.assert_array_equal(ours.support_, ref.support_)
        np.testing.assert_allclose(ours.dual_coef_, ref.dual_coef_, atol=1e-3)


@pytest.mark.parametrize("class_weight", ["balanced", {"ham": 3.0, "eggs": 0.5}])
def test_class_weight_and_string_labels(class_weight):
    X, y = data(3)
    labels = np.array(["ham", "eggs", "spam"])[y]
    ours = kanok.SVC(class_weight=class_weight, tol=TOL).fit(X, labels)
    ref = sk.SVC(class_weight=class_weight, tol=TOL).fit(X, labels)
    np.testing.assert_array_equal(ours.classes_, ref.classes_)
    np.testing.assert_allclose(ours.class_weight_, ref.class_weight_)
    np.testing.assert_allclose(ours.decision_function(X), ref.decision_function(X), atol=1e-4)
    assert np.mean(ours.predict(X) == ref.predict(X)) > 0.99
    assert ours.score(X, labels) == pytest.approx(ref.score(X, labels), abs=0.01)


def test_gamma_options_and_break_ties():
    X, y = data(3)
    for gamma in ("scale", "auto", 0.3):
        ours, ref = kanok.SVC(gamma=gamma, tol=TOL).fit(X, y), sk.SVC(gamma=gamma, tol=TOL).fit(X, y)
        assert ours._gamma == pytest.approx(ref._gamma, rel=1e-14)
        np.testing.assert_allclose(ours.decision_function(X), ref.decision_function(X), atol=1e-4)
    ties = kanok.SVC(break_ties=True).fit(X, y)
    np.testing.assert_array_equal(ties.predict(X), ties.decision_function(X).argmax(axis=1))
    # Constant features: gamma="scale" falls back to 1.
    assert kanok.SVC().fit(np.ones((4, 2)), [0, 1, 0, 1])._gamma == 1.0


def test_shifted_data_keeps_precision():
    # RBF depends only on differences; far from the origin a norm-based formula would lose digits.
    X, y = data(2)
    X = np.round(X * 2**10) / 2**10  # so that adding 2**20 is exact
    a = kanok.SVC(gamma=0.2, tol=TOL).fit(X, y).decision_function(X)
    b = kanok.SVC(gamma=0.2, tol=TOL).fit(X + 2.0**20, y).decision_function(X + 2.0**20)
    np.testing.assert_array_equal(a, b)


def test_tiny_cache_gives_the_same_model():
    X, y = data(2)
    a, b = kanok.SVC(cache_size=1e-6).fit(X, y), kanok.SVC().fit(X, y)
    np.testing.assert_array_equal(a.dual_coef_, b.dual_coef_)


def test_interop():
    X, y = data(2)
    model = kanok.SVC(C=0.5, kernel="linear")
    assert repr(model) == "SVC(C=0.5, kernel='linear')"
    assert clone(model).get_params() == model.get_params()
    pipe = make_pipeline(StandardScaler(), kanok.SVC()).fit(X, y)
    assert pipe.score(X, y) > 0.85
    search = GridSearchCV(kanok.SVC(), {"C": [0.1, 1.0, 10.0]}, cv=3).fit(X, y)
    ref = GridSearchCV(sk.SVC(), {"C": [0.1, 1.0, 10.0]}, cv=3).fit(X, y)
    assert search.best_score_ == pytest.approx(ref.best_score_, abs=0.01)


def test_errors():
    X, y = data(2)
    with pytest.raises(NotFittedError):
        kanok.SVC().predict(X)
    with pytest.raises(ValueError, match="greater than one"):
        kanok.SVC().fit(X, np.zeros(len(y)))
    with pytest.raises(ValueError, match="positive weight"):
        kanok.SVC().fit(X, y, sample_weight=(y == 0).astype(float))
    with pytest.raises(ValueError, match="NaN"):
        kanok.SVC().fit(np.where(X > 2, np.nan, X), y)
    with pytest.raises(ValueError, match="samples"):
        kanok.SVC().fit(X, y[:-1])
    for bad, match in [
        ({"C": 0.0}, "C must"),
        ({"tol": 0.0}, "tol"),
        ({"gamma": -1.0}, "gamma"),
        ({"gamma": "big"}, "gamma"),
        ({"kernel": "cosine"}, "kernel"),
        ({"degree": -1}, "degree"),
        ({"max_iter": -2}, "max_iter"),
        ({"class_weight": {7: 1.0}}, "class_weight"),
        ({"decision_function_shape": "all"}, "decision_function_shape"),
        ({"kernel": "poly", "degree": 400, "coef0": 1e3}, "overflow"),
    ]:
        with pytest.raises(ValueError, match=match):
            kanok.SVC(**bad).fit(X, y)
    with pytest.warns(ConvergenceWarning):
        kanok.SVC(max_iter=2).fit(X, y)
    with pytest.raises(AttributeError, match="linear"):
        _ = kanok.SVC().fit(X, y).coef_
    with pytest.raises(ValueError, match="features"):
        kanok.SVC().fit(X, y).predict(X[:, :3])


# ---------------------------------------------------------------- regression


def reg_data(n=400):
    # Standardized: on the raw features the polynomial kernel is so badly
    # conditioned that both libraries need millions of steps.
    X, y = make_friedman1(n, n_features=6, noise=0.5, random_state=0)
    return StandardScaler().fit_transform(X), y / 5.0


@pytest.mark.parametrize("n", [400, 2000])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", KERNELS)
def test_svr_is_optimal(name, weighted, n):
    if name == "poly" and n > 400:
        pytest.skip("needs tens of millions of steps at this tol (scikit-learn too)")
    X, y = reg_data(n)
    params, sw = KERNELS[name], weights(n) if weighted else np.ones(n)
    m = kanok.SVR(C=2.0, epsilon=0.05, tol=TOL, **params).fit(X, y, sample_weight=sw)
    np.testing.assert_array_equal(X[m.support_], m.support_vectors_)
    C = 2.0 * sw
    beta = np.zeros(n)
    beta[m.support_] = m.dual_coef_[0]
    assert np.all(np.abs(beta) <= C) and abs(beta.sum()) < 1e-10
    K = kernel_matrix(params, X, X, X)
    f = K @ beta + m.intercept_[0]
    np.testing.assert_allclose(m.predict(X), f, atol=1e-8)

    r, slack = y - f, 5 * TOL
    free = (beta != 0) & (np.abs(beta) < C)
    bound = (beta != 0) & (np.abs(beta) == C)
    used = C > 0
    assert np.all(np.abs(r[(beta == 0) & used]) <= 0.05 + slack)
    assert np.all(np.abs(r[free] - 0.05 * np.sign(beta[free])) <= slack)
    assert np.all(r[bound] * np.sign(beta[bound]) >= 0.05 - slack)
    if name != "sigmoid":
        quad = beta @ K @ beta
        primal = 0.5 * quad + C @ np.maximum(0.0, np.abs(r) - 0.05)
        dual = y @ beta - 0.05 * np.abs(beta).sum() - 0.5 * quad
        assert -1e-12 < (primal - dual) / primal < 1e-8


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", KERNELS)
def test_svr_matches_sklearn(name, weighted):
    X, y = reg_data()
    sw = weights(len(y)) if weighted else None
    params = {"C": 2.0, "epsilon": 0.05, "tol": TOL, **KERNELS[name]}
    ours = kanok.SVR(**params).fit(X, y, sample_weight=sw)
    ref = sk.SVR(**params).fit(X, y, sample_weight=sw)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=ATOL[name])
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=10 * ATOL[name])
    assert ours.score(X, y) == pytest.approx(ref.score(X, y), abs=1e-3)
    assert ours.dual_coef_.shape[0] == ref.dual_coef_.shape[0] == 1
    if name == "linear":
        np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-3)
    if name == "rbf" and not weighted:
        np.testing.assert_array_equal(ours.support_, ref.support_)


def test_svr_interop_and_errors():
    X, y = reg_data()
    flat = kanok.SVR(epsilon=100.0).fit(X, y)
    assert len(flat.support_) == 0 and np.ptp(flat.predict(X)) == 0.0
    assert flat.predict(X)[0] == pytest.approx(sk.SVR(epsilon=100.0).fit(X, y).predict(X)[0])
    model = kanok.SVR(C=3.0)
    assert repr(model) == "SVR(C=3.0)" and clone(model).get_params() == model.get_params()
    assert make_pipeline(StandardScaler(), kanok.SVR()).fit(X, y).score(X, y) > 0.7
    with pytest.raises(NotFittedError):
        kanok.SVR().predict(X)
    with pytest.raises(ValueError, match="epsilon"):
        kanok.SVR(epsilon=-0.1).fit(X, y)
    with pytest.raises(ValueError, match="NaN"):
        kanok.SVR().fit(X, np.where(y > 2, np.nan, y))
    with pytest.warns(ConvergenceWarning):
        kanok.SVR(max_iter=2).fit(X, y)
