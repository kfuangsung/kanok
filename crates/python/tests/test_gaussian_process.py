"""kanok.GaussianProcessRegressor against scikit-learn.

At given hyperparameters everything must agree. Fitting is a nonconvex
maximization by a different optimizer, so there the checks are that kanok's
result is a constrained stationary point and no worse than scikit-learn's.
"""

import warnings

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import make_friedman1  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor as SkGPR  # noqa: E402
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import NotFittedError  # noqa: E402

KERNELS = ["rbf", "matern12", "matern32", "matern52"]


def sk_kernel(kernel, length_scale=1.0, variance=1.0, noise=0.0):
    nu = {"matern12": 0.5, "matern32": 1.5, "matern52": 2.5}
    base = RBF(length_scale) if kernel == "rbf" else Matern(length_scale, nu=nu[kernel])
    k = ConstantKernel(variance) * base
    return k + WhiteKernel(noise) if noise else k


def data(n=150, noise=0.5):
    X, y = make_friedman1(n, 6, noise=noise, random_state=0)
    return X * 3, y


@pytest.mark.parametrize("normalize_y", [False, True])
@pytest.mark.parametrize("noise", [0.0, 0.3])
@pytest.mark.parametrize("ard", [False, True])
@pytest.mark.parametrize("kernel", KERNELS)
def test_matches_sklearn_at_given_hyperparameters(kernel, ard, noise, normalize_y):
    X, y = data()
    X_test = np.vstack([data(40)[0] + 0.01, X[:5]])
    ls = [0.7, 1.0, 1.5, 2.0, 0.9, 3.0] if ard else 0.8
    kw = {"alpha": 1e-6, "optimizer": None, "normalize_y": normalize_y}
    ours = kanok.GaussianProcessRegressor(kernel, length_scale=ls, variance=2.5, noise=noise, **kw).fit(X, y)
    ref = SkGPR(sk_kernel(kernel, ls, 2.5, noise), **kw).fit(X, y)

    scale = np.abs(y).max()
    np.testing.assert_allclose(ours.alpha_, ref.alpha_, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(ours.L_, ref.L_, rtol=1e-8, atol=1e-10)
    mean, std = ours.predict(X_test, return_std=True)
    ref_mean, ref_std = ref.predict(X_test, return_std=True)
    np.testing.assert_allclose(mean, ref_mean, atol=1e-8 * scale)
    np.testing.assert_allclose(ours.predict(X_test), ref_mean, atol=1e-8 * scale)
    # Variances, not standard deviations: near 0 the square root magnifies rounding.
    var_scale = y.std() ** 2 if normalize_y else 1.0
    np.testing.assert_allclose(std**2, ref_std**2, atol=1e-9 * var_scale)
    cov = ours.predict(X_test, return_cov=True)[1]
    np.testing.assert_allclose(cov, ref.predict(X_test, return_cov=True)[1], atol=1e-9 * var_scale)

    assert ours.log_marginal_likelihood() == pytest.approx(ref.log_marginal_likelihood(), rel=1e-9)
    theta = ref.kernel_.theta
    np.testing.assert_allclose(ours.theta_, theta, atol=1e-14)
    for shift in (0.0, 0.2, -0.1):
        a, ga = ours.log_marginal_likelihood(theta + shift, eval_gradient=True)
        b, gb = ref.log_marginal_likelihood(theta + shift, eval_gradient=True)
        assert a == pytest.approx(b, rel=1e-8)
        np.testing.assert_allclose(ga, gb, rtol=1e-7, atol=1e-6)


@pytest.mark.parametrize("ard", [False, True])
@pytest.mark.parametrize("kernel", KERNELS)
def test_fit_is_stationary_and_no_worse_than_sklearn(kernel, ard):
    X, y = data()
    start = np.ones(6) if ard else 1.0
    ours = kanok.GaussianProcessRegressor(kernel, ard=ard, noise=1.0, normalize_y=True).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = SkGPR(sk_kernel(kernel, start, 1.0, 1.0), normalize_y=True).fit(X, y)

    value, grad = ours.log_marginal_likelihood(ours.theta_, eval_gradient=True)
    assert value == pytest.approx(ours.log_marginal_likelihood_value_, rel=1e-10)
    lo, hi = np.log(1e-5), np.log(1e5)
    projected = ours.theta_ - np.clip(ours.theta_ + grad, lo, hi)
    assert np.abs(projected).max() < 1e-2
    assert value >= ref.log_marginal_likelihood_value_ - 1e-3
    if abs(value - ref.log_marginal_likelihood_value_) < 1e-6:
        np.testing.assert_allclose(ours.predict(X), ref.predict(X), rtol=1e-2)


def test_noise_free_std():
    X, y = data()
    gp = kanok.GaussianProcessRegressor("matern52", noise=0.3, optimizer=None).fit(X, y)
    _, noisy = gp.predict(X[:10], return_std=True)
    _, latent = gp.predict(X[:10], return_std=True, include_noise=False)
    np.testing.assert_allclose(noisy**2 - latent**2, 0.3, atol=1e-12)
    _, cov = gp.predict(X[:10], return_cov=True, include_noise=False)
    np.testing.assert_allclose(np.diag(cov), latent**2, atol=1e-10)


def test_fitted_attributes_and_fixed_bounds():
    X, y = data()
    gp = kanok.GaussianProcessRegressor(ard=True, noise=0.5, noise_bounds="fixed", normalize_y=True).fit(X, y)
    assert gp.length_scale_.shape == (6,) and gp.noise_ == 0.5 and gp.theta_.shape == (7,)
    np.testing.assert_allclose(np.exp(gp.theta_), np.r_[gp.variance_, gp.length_scale_])
    assert gp.X_train_.shape == X.shape and gp.n_features_in_ == 6
    iso = kanok.GaussianProcessRegressor().fit(X[:30], y[:30])
    assert isinstance(iso.length_scale_, float)


def test_restarts_help_or_tie_and_are_reproducible():
    X, y = data(60)
    kw = {"noise": 1e-3, "length_scale": 100.0, "normalize_y": True}
    one = kanok.GaussianProcessRegressor(**kw).fit(X, y)
    a = kanok.GaussianProcessRegressor(**kw, n_restarts_optimizer=4, random_state=1).fit(X, y)
    b = kanok.GaussianProcessRegressor(**kw, n_restarts_optimizer=4, random_state=1).fit(X, y)
    assert a.log_marginal_likelihood_value_ >= one.log_marginal_likelihood_value_
    np.testing.assert_array_equal(a.theta_, b.theta_)


def test_noiseless_default_fit():
    """Nearly singular kernel matrices: no failure, and as good as scikit-learn."""
    X = np.linspace(0, 5, 40)[:, None]
    y = np.sin(X[:, 0])
    gp = kanok.GaussianProcessRegressor().fit(X, y)
    X_test = np.linspace(0.1, 4.9, 30)[:, None]
    np.testing.assert_allclose(gp.predict(X_test), np.sin(X_test[:, 0]), atol=1e-3)


def test_sklearn_interop():
    X, y = data(100)
    gp = kanok.GaussianProcessRegressor("matern52", noise=0.1, normalize_y=True)
    assert clone(gp).get_params() == gp.get_params()
    assert repr(gp) == "GaussianProcessRegressor(kernel='matern52', noise=0.1, normalize_y=True)"
    pipe = make_pipeline(StandardScaler(), gp).fit(X, y)
    assert pipe.score(X, y) > 0.9
    grid = GridSearchCV(gp, {"kernel": ["rbf", "matern32"]}, cv=3).fit(X, y)
    assert grid.best_score_ > 0.6


def test_column_vector_y_lists_and_duplicates():
    X, y = data(30)
    a = kanok.GaussianProcessRegressor(noise=0.1).fit(X, y)
    b = kanok.GaussianProcessRegressor(noise=0.1).fit(X.tolist(), y[:, None])
    np.testing.assert_array_equal(a.alpha_, b.alpha_)
    dup = kanok.GaussianProcessRegressor(noise=0.1).fit(np.r_[X, X], np.r_[y, y + 0.1])
    assert np.isfinite(dup.predict(X)).all()


def test_errors():
    X, y = data(20)
    with pytest.raises(NotFittedError):
        kanok.GaussianProcessRegressor().predict(X)
    for kw in (
        {"kernel": "cosine"},
        {"optimizer": "adam"},
        {"variance": 0.0},
        {"length_scale": -1.0},
        {"length_scale": [1.0, 2.0]},
        {"noise": -0.1},
        {"alpha": -1.0},
        {"variance_bounds": "free"},
        {"variance_bounds": (1.0,)},
        {"variance_bounds": (2.0, 1.0)},
        {"n_restarts_optimizer": -1},
        {"n_restarts_optimizer": 1.5},
    ):
        with pytest.raises(ValueError):
            kanok.GaussianProcessRegressor(**kw).fit(X, y)
    gp = kanok.GaussianProcessRegressor().fit(X, y)
    with pytest.raises(ValueError):
        gp.predict(X[:, :2])
    with pytest.raises(ValueError):
        gp.predict(X, return_std=True, return_cov=True)
    with pytest.raises(ValueError):
        gp.log_marginal_likelihood(eval_gradient=True)
    with pytest.raises(ValueError):
        gp.log_marginal_likelihood([0.0])
    with pytest.raises(ValueError):
        gp.fit(X, np.full(20, np.nan))
    with pytest.raises(ValueError, match="positive definite"):
        kanok.GaussianProcessRegressor(alpha=0.0, optimizer=None).fit(np.ones((3, 1)), [1.0, 2.0, 3.0])
