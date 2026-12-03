"""kanok.TSNE against scikit-learn's TSNE.

The divergence and its gradient at a given map are deterministic, so they must
match. scikit-learn rounds distances (and, with Barnes-Hut, everything) to
float32 and tunes each Gaussian only to 1e-5, which limits how closely. Whole
runs are chaotic: tiny differences grow, so finished maps are compared by
divergence and by how well they keep neighborhoods.
"""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from scipy.spatial.distance import pdist, squareform  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.manifold import TSNE as SKTSNE  # noqa: E402
from sklearn.manifold import _t_sne, trustworthiness  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

import kanok  # noqa: E402
from kanok import _kanok  # noqa: E402
from kanok._base import NotFittedError  # noqa: E402


@pytest.fixture(scope="module")
def digits():
    return load_digits().data


def some(n, d, seed=0):
    rng = np.random.RandomState(seed)
    return rng.randn(n, d) + 4 * rng.randint(0, 3, (n, 1)), rng.randn(n, 2) * 3


def sq_distances(X, metric):
    d = squareform(pdist(X, "cosine" if metric == "cosine" else "euclidean"))
    return d**2


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("perplexity", [5.0, 30.0])
def test_exact_objective_matches(metric, perplexity):
    X, Y = some(150, 8)
    P = _t_sne._joint_probabilities(sq_distances(X, metric), perplexity, 0)
    kl, grad = _t_sne._kl_divergence(Y.ravel(), P, 1, 150, 2)
    ours_kl, ours_grad = _kanok.tsne_objective(X, Y, perplexity, metric, "exact")
    assert ours_kl == pytest.approx(kl, rel=1e-4)
    np.testing.assert_allclose(ours_grad.ravel(), grad, atol=1e-4 * np.abs(grad).max())


@pytest.mark.parametrize("angle", [0.0, 0.5])
def test_barnes_hut_objective_matches(digits, angle):
    rng = np.random.RandomState(1)
    # Digits has integer distances; the noise breaks ties between neighbors,
    # which the two libraries may resolve differently.
    X = digits[:600] + 1e-3 * rng.randn(600, 64)
    Y = rng.randn(600, 2) * 10
    graph = NearestNeighbors(n_neighbors=91).fit(X).kneighbors_graph(mode="distance")
    graph.data **= 2
    P = _t_sne._joint_probabilities_nn(graph, 30.0, 0)
    kl, grad = _t_sne._kl_divergence_bh(Y.astype(np.float32).ravel(), P, 1, 600, 2, angle=angle)
    ours_kl, ours_grad = _kanok.tsne_objective(X, Y, 30.0, "euclidean", "barnes_hut", angle)
    # At an angle above 0 the two trees differ, so both are approximations.
    tol = 1e-5 if angle == 0 else 0.02
    assert ours_kl == pytest.approx(kl, rel=tol)
    np.testing.assert_allclose(ours_grad.ravel(), grad, atol=tol * np.abs(grad).max())


def test_barnes_hut_error_is_no_larger_than_scikit_learns(digits):
    X = digits[:600]
    Y = kanok.TSNE(random_state=0, max_iter=400).fit_transform(X)
    exact = _kanok.tsne_objective(X, Y, 30.0, "euclidean", "barnes_hut", 0.0)[1]
    ours = _kanok.tsne_objective(X, Y, 30.0, "euclidean", "barnes_hut", 0.5)[1]
    graph = NearestNeighbors(n_neighbors=91).fit(X).kneighbors_graph(mode="distance")
    graph.data **= 2
    P = _t_sne._joint_probabilities_nn(graph, 30.0, 0)
    theirs = _t_sne._kl_divergence_bh(Y.astype(np.float32).ravel(), P, 1, 600, 2, angle=0.5)[1]
    error = np.linalg.norm(ours - exact)
    assert error <= 1.5 * np.linalg.norm(theirs.reshape(-1, 2) - exact)


def test_three_dimensions_use_the_true_gradient():
    """scikit-learn's gradient for 3-D maps is not the derivative of its divergence; ours is."""
    X, _ = some(60, 5)
    Y = np.random.RandomState(2).randn(60, 3)
    _, grad = _kanok.tsne_objective(X, Y, 10.0, "euclidean", "exact")
    h = 1e-5
    for i, a in [(0, 0), (17, 1), (59, 2)]:
        step = np.zeros_like(Y)
        step[i, a] = h
        up = _kanok.tsne_objective(X, Y + step, 10.0, "euclidean", "exact")[0]
        down = _kanok.tsne_objective(X, Y - step, 10.0, "euclidean", "exact")[0]
        assert grad[i, a] == pytest.approx((up - down) / (2 * h), abs=1e-8)


def test_digits_quality(digits):
    ours_kl, theirs_kl, ours_tw, theirs_tw = [], [], [], []
    X = digits[:1000]
    for seed in range(3):
        ours = kanok.TSNE(init="random", random_state=seed).fit(X)
        theirs = SKTSNE(init="random", random_state=seed).fit(X)
        ours_kl.append(ours.kl_divergence_)
        theirs_kl.append(theirs.kl_divergence_)
        ours_tw.append(trustworthiness(X, ours.embedding_))
        theirs_tw.append(trustworthiness(X, theirs.embedding_))
    assert np.mean(ours_kl) <= np.mean(theirs_kl) + 0.03
    assert np.mean(ours_tw) >= np.mean(theirs_tw) - 0.003


@pytest.mark.parametrize("method", ["barnes_hut", "exact"])
def test_default_start_matches_scikit_learns_quality(digits, method):
    X = digits[:500]
    ours = kanok.TSNE(method=method, random_state=0).fit(X)
    theirs = SKTSNE(method=method, random_state=0).fit(X)
    assert ours.kl_divergence_ <= theirs.kl_divergence_ + 0.03
    assert ours.learning_rate_ == theirs.learning_rate_
    assert ours.embedding_.shape == (500, 2)
    assert trustworthiness(X, ours.embedding_) >= trustworthiness(X, theirs.embedding_) - 0.005


@pytest.mark.parametrize("rate, exaggeration, tol", [(1.0, 1.0, 1e-5), (0.1, 2.0, 1e-4)])
def test_same_start_same_path(rate, exaggeration, tol):
    """Gentle settings, where rounding differences don't grow: 300 identical steps.

    (Not max_iter=250, where scikit-learn runs an empty second phase and reports
    no divergence.)
    """
    X, Y = some(80, 6)
    params = dict(method="exact", max_iter=300, perplexity=10, learning_rate=rate, early_exaggeration=exaggeration)
    ours = kanok.TSNE(init=Y, **params).fit(X)
    theirs = SKTSNE(init=Y, **params).fit(X)
    assert np.abs(ours.embedding_ - Y).max() > 1.0
    np.testing.assert_allclose(ours.embedding_, theirs.embedding_, atol=tol * np.abs(Y).max())
    assert ours.kl_divergence_ == pytest.approx(theirs.kl_divergence_, rel=tol)
    assert ours.n_iter_ == theirs.n_iter_ == 299


def test_reproducible_and_seeded(digits):
    X = digits[:200]
    a = kanok.TSNE(init="random", random_state=3, max_iter=300).fit_transform(X)
    b = kanok.TSNE(init="random", random_state=3, max_iter=300).fit_transform(X)
    np.testing.assert_array_equal(a, b)


def test_scikit_learn_interface(digits):
    X = digits[:100]
    model = kanok.TSNE(perplexity=10, max_iter=300, random_state=0)
    assert clone(model).get_params() == model.get_params()
    with pytest.raises(NotFittedError):
        model.get_feature_names_out()
    Y = model.fit_transform(X)
    assert Y is model.embedding_
    assert model.n_features_in_ == 64
    assert list(model.get_feature_names_out()) == ["tsne0", "tsne1"]
    assert not hasattr(model, "transform")


def test_errors(digits):
    X = digits[:50]
    for params, message in [
        ({"perplexity": 50}, "perplexity"),
        ({"n_components": 4}, "n_components"),
        ({"max_iter": 100}, "max_iter"),
        ({"angle": 2.0}, "angle"),
        ({"learning_rate": "fast"}, "learning_rate"),
        ({"learning_rate": -1.0}, "learning_rate"),
        ({"metric": "manhattan"}, "metric"),
        ({"method": "fft"}, "method"),
        ({"init": "spectral"}, "init"),
        ({"init": np.zeros((50, 3))}, "init"),
        ({"random_state": -1}, "random_state"),
    ]:
        with pytest.raises(ValueError, match=message):
            kanok.TSNE(**{"perplexity": 10, **params}).fit(X)
    with pytest.raises(ValueError, match="NaN"):
        kanok.TSNE(perplexity=10).fit(np.full((50, 2), np.nan))
    with pytest.raises(ValueError, match="zeros"):
        kanok.TSNE(perplexity=10, metric="cosine").fit(np.zeros((50, 2)))
