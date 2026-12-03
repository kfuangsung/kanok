"""kanok.PCA against scikit-learn's PCA.

The full and covariance-eigh solvers are deterministic, so components (with
scikit-learn's sign convention), variances and projections must match. A
component is only determined up to rounding when its variance stands clear of
zero: directions in the null space (e.g. the last one of 40 centered samples)
are arbitrary in both libraries, so the comparison covers components with a
variance ratio above 1e-9 and checks the rest only by value.
"""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone  # noqa: E402
from sklearn.decomposition import PCA as SKPCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import NotFittedError  # noqa: E402

SHAPES = [(2000, 30), (300, 40), (40, 300), (100, 100)]


def data(n, d, seed=0, decay=0.9):
    rng = np.random.RandomState(seed)
    return (rng.randn(n, d) * decay ** np.arange(d)) @ rng.randn(d, d) + 3.0


def assert_same_pca(ours, ref, X):
    assert ours.n_components_ == ref.n_components_
    np.testing.assert_allclose(ours.mean_, ref.mean_, rtol=1e-13)
    big = ref.explained_variance_ratio_ > 1e-9
    np.testing.assert_allclose(ours.components_[big], ref.components_[big], atol=1e-8)
    np.testing.assert_allclose(ours.explained_variance_[big], ref.explained_variance_[big], rtol=1e-8)
    np.testing.assert_allclose(ours.singular_values_[big], ref.singular_values_[big], rtol=1e-8)
    np.testing.assert_allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-8, atol=1e-12)
    scale = ref.explained_variance_[0]
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_, atol=1e-9 * scale)
    assert ours.noise_variance_ == pytest.approx(ref.noise_variance_, rel=1e-8, abs=1e-9 * scale)
    Zo, Zr = ours.transform(X)[:, big], ref.transform(X)[:, big]
    np.testing.assert_allclose(Zo, Zr, atol=1e-7 * np.abs(Zr).max())


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("solver", ["full", "covariance_eigh"])
@pytest.mark.parametrize("n_components", [None, 5, 0.9])
def test_exact_solvers_match(shape, solver, n_components):
    X = data(*shape)
    ours = kanok.PCA(n_components, svd_solver=solver).fit(X)
    ref = SKPCA(n_components, svd_solver=solver).fit(X)
    assert_same_pca(ours, ref, X)


@pytest.mark.parametrize("shape", SHAPES)
def test_whiten_and_inverse(shape):
    X = data(*shape, seed=1)
    k = min(shape) // 2
    ours = kanok.PCA(k, whiten=True, svd_solver="full").fit(X)
    ref = SKPCA(k, whiten=True, svd_solver="full").fit(X)
    Z = ours.transform(X)
    np.testing.assert_allclose(Z, ref.transform(X), atol=1e-8)
    np.testing.assert_allclose(Z.var(axis=0, ddof=1), 1.0, rtol=1e-8)
    np.testing.assert_allclose(ours.inverse_transform(Z), ref.inverse_transform(Z), atol=1e-8)
    full = kanok.PCA(svd_solver="full").fit(X)
    np.testing.assert_allclose(full.inverse_transform(full.transform(X)), X, atol=1e-9)


@pytest.mark.parametrize("shape", [(2000, 600), (600, 2000), (5000, 100)])
def test_randomized_matches_exact(shape):
    X = data(*shape, seed=2, decay=0.8)
    ours = kanok.PCA(10, svd_solver="randomized", random_state=0).fit(X)
    exact = SKPCA(10, svd_solver="full").fit(X)
    np.testing.assert_allclose(ours.components_, exact.components_, atol=1e-6)
    np.testing.assert_allclose(ours.explained_variance_, exact.explained_variance_, rtol=1e-8)
    ref = SKPCA(10, svd_solver="randomized", random_state=0).fit(X)
    np.testing.assert_allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-8)
    assert ours.noise_variance_ == pytest.approx(ref.noise_variance_, rel=1e-8)


@pytest.mark.parametrize("shape", [(1000, 50), (100, 300), (600, 2000), (2000, 600), (400, 400)])
@pytest.mark.parametrize("n_components", [None, 10, 0.5])
def test_auto_picks_the_same_solver(shape, n_components):
    X = np.random.RandomState(3).randn(*shape)
    ours = kanok.PCA(n_components, random_state=0).fit(X)
    ref = SKPCA(n_components, random_state=0).fit(X)
    assert ours._fit_svd_solver == ref._fit_svd_solver


def test_interop():
    X = data(500, 20, seed=4)
    y = (X[:, 0] > X[:, 0].mean()).astype(int)
    model = kanok.PCA(3, whiten=True)
    assert repr(model) == "PCA(n_components=3, whiten=True)"
    assert clone(model).get_params() == model.get_params()
    assert model.fit_transform(X).shape == (500, 3)
    assert list(model.get_feature_names_out()) == ["pca0", "pca1", "pca2"]
    pipe = make_pipeline(kanok.PCA(5), LogisticRegression()).fit(X, y)
    assert pipe.score(X, y) > 0.8


def test_errors():
    X = data(50, 10, seed=5)
    with pytest.raises(NotFittedError):
        kanok.PCA().transform(X)
    with pytest.raises(ValueError, match="n_components"):
        kanok.PCA(11).fit(X)
    with pytest.raises(ValueError, match="n_components"):
        kanok.PCA(1.5).fit(X)
    with pytest.raises(ValueError, match="svd_solver"):
        kanok.PCA(svd_solver="arpack").fit(X)
    with pytest.raises(ValueError, match="NaN"):
        kanok.PCA().fit(np.where(X > 4, np.nan, X))
    with pytest.raises(ValueError, match="features"):
        kanok.PCA(2).fit(X).transform(X[:, :3])


def test_device():
    X = np.arange(20.0).reshape(10, 2)
    with pytest.raises(ValueError, match="device"):
        kanok.PCA(2, device="tpu").fit(X)
    try:
        import kanok_gpu  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pip install kanok-gpu"):
            kanok.PCA(2, device="cuda").fit(X)
