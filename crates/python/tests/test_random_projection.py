"""kanok random projections against scikit-learn's.

The matrices are random, so they are compared by distribution (entry
values, density, scale) and by what they are for: preserving distances.
"""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn import random_projection as sk  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import euclidean_distances  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import NotFittedError  # noqa: E402
from kanok.random_projection import johnson_lindenstrauss_min_dim  # noqa: E402


@pytest.fixture(scope="module")
def X():
    # Not seed 0: scikit-learn would draw its matrix from the same stream as the data.
    return np.random.RandomState(42).randn(300, 5000)


def test_jl_bound_equals_sklearn():
    n = np.array([10, 100, 1_000, 1_000_000, 10**9])
    for eps in [0.01, 0.1, 0.3, 0.5, 0.99]:
        np.testing.assert_array_equal(
            johnson_lindenstrauss_min_dim(n, eps=eps), sk.johnson_lindenstrauss_min_dim(n, eps=eps)
        )
    assert johnson_lindenstrauss_min_dim(1000, eps=0.2) == sk.johnson_lindenstrauss_min_dim(1000, eps=0.2)
    with pytest.raises(ValueError, match="eps"):
        johnson_lindenstrauss_min_dim(10, eps=1.0)


@pytest.mark.parametrize("cls", ["GaussianRandomProjection", "SparseRandomProjection"])
def test_auto_dimension_and_distances(X, cls):
    ours = getattr(kanok, cls)(eps=0.3, random_state=0).fit(X)
    ref = getattr(sk, cls)(eps=0.3, random_state=0).fit(X)
    assert ours.n_components_ == ref.n_components_
    Z = ours.transform(X)
    components = ours.components_
    dense = components.toarray() if hasattr(components, "toarray") else components
    np.testing.assert_allclose(Z, X @ dense.T, atol=1e-10)
    d0 = euclidean_distances(X, squared=True)[np.triu_indices(300, 1)]
    d1 = euclidean_distances(Z, squared=True)[np.triu_indices(300, 1)]
    ratio = d1 / d0
    assert np.mean(np.abs(ratio - 1) < 0.3) > 0.99
    ref_ratio = euclidean_distances(ref.transform(X), squared=True)[np.triu_indices(300, 1)] / d0
    assert ratio.std() == pytest.approx(ref_ratio.std(), rel=0.1)  # same spread as scikit-learn


def test_gaussian_distribution(X):
    c = kanok.GaussianRandomProjection(200, random_state=1).fit(X).components_
    assert c.shape == (200, 5000)
    assert abs(c.mean()) < 1e-3
    assert c.var() == pytest.approx(1 / 200, rel=0.01)


@pytest.mark.parametrize("density", ["auto", 0.1, 1 / 3])
def test_sparse_distribution(X, density):
    ours = kanok.SparseRandomProjection(100, density=density, random_state=2).fit(X)
    ref = sk.SparseRandomProjection(100, density=density, random_state=2).fit(X)
    assert ours.density_ == pytest.approx(ref.density_)
    c = ours.components_
    nnz = c.nnz / (100 * 5000)
    assert nnz == pytest.approx(ref.density_, rel=0.05)
    values = np.unique(np.abs(c.data))
    np.testing.assert_allclose(values, np.unique(np.abs(ref.components_.data)), rtol=1e-12)
    assert np.mean(c.data > 0) == pytest.approx(0.5, abs=0.02)


def test_seeding_and_interop(X):
    a = kanok.SparseRandomProjection(50, random_state=3).fit_transform(X)
    b = kanok.SparseRandomProjection(50, random_state=3).fit_transform(X)
    np.testing.assert_array_equal(a, b)
    model = kanok.GaussianRandomProjection(20, random_state=0)
    assert clone(model).get_params() == model.get_params()
    assert model.fit(X).get_feature_names_out()[0] == "gaussianrandomprojection0"


def test_errors(X):
    with pytest.raises(NotFittedError):
        kanok.GaussianRandomProjection().transform(X)
    with pytest.raises(ValueError, match="target dimension"):
        kanok.GaussianRandomProjection().fit(X[:, :50])  # auto needs more than 50
    with pytest.raises(ValueError, match="density"):
        kanok.SparseRandomProjection(10, density=0.0).fit(X)
    with pytest.raises(ValueError, match="n_components"):
        kanok.SparseRandomProjection(0).fit(X)
    with pytest.warns(UserWarning, match="higher than the number of features"):
        kanok.GaussianRandomProjection(100).fit(X[:, :10])
    with pytest.raises(ValueError, match="features"):
        kanok.SparseRandomProjection(10).fit(X).transform(X[:, :3])
