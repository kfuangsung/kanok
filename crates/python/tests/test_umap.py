"""UMAP. The tests marked ``reference`` compare with umap-learn and are skipped without it."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.manifold import trustworthiness
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

import kanok


@pytest.fixture(scope="module")
def digits():
    d = load_digits()
    return d.data, d.target


def label_accuracy(Y, labels):
    _, ids = NearestNeighbors(n_neighbors=6).fit(Y).kneighbors(Y)
    return np.mean(labels[ids[:, 1:]] == labels[:, None])


@pytest.mark.parametrize("init", ["spectral", "pca", "random"])
@pytest.mark.parametrize("seed", [0, None])
def test_digits_quality(digits, init, seed):
    X, y = digits
    Y = kanok.UMAP(init=init, random_state=seed).fit_transform(X)
    assert Y.shape == (1797, 2) and Y.dtype == np.float32
    assert trustworthiness(X, Y, n_neighbors=15) > 0.97
    assert label_accuracy(Y, y) > 0.95


def test_cosine_ignores_row_scale(digits):
    X, _ = digits
    scale = 2.0 ** np.random.default_rng(0).integers(-3, 4, (len(X), 1))
    a = kanok.UMAP(metric="cosine", random_state=0, init="random").fit(X)
    b = kanok.UMAP(metric="cosine", random_state=0, init="random").fit(X * scale)
    np.testing.assert_allclose(a.graph_.toarray(), b.graph_.toarray(), atol=1e-6)
    assert trustworthiness(X, a.embedding_, n_neighbors=15, metric="cosine") > 0.97


def test_seeds(digits):
    X = digits[0][:300]
    a, b, c = (kanok.UMAP(random_state=s).fit_transform(X) for s in (1, 1, 2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_transform(digits):
    X, y = digits
    m = kanok.UMAP(random_state=0).fit(X[:1400])
    new = m.transform(X[1400:])
    assert new.shape == (397, 2)
    np.testing.assert_array_equal(new, m.transform(X[1400:]))
    np.testing.assert_array_equal(m.transform(X[:1400]), m.embedding_)
    knn = KNeighborsClassifier(5).fit(m.embedding_, y[:1400])
    direct = KNeighborsClassifier(5).fit(X[:1400], y[:1400]).score(X[1400:], y[1400:])
    assert knn.score(new, y[1400:]) > direct - 0.04
    with pytest.raises(ValueError):
        m.transform(X[:, :5])


def test_large_data_uses_the_index():
    rng = np.random.default_rng(0)
    centers = rng.normal(scale=6, size=(8, 10))
    y = rng.integers(0, 8, 11_000)
    X = centers[y] + rng.normal(size=(11_000, 10))
    m = kanok.UMAP(n_epochs=50, random_state=0).fit(X)
    assert label_accuracy(m.embedding_, y) > 0.99
    new_y = rng.integers(0, 8, 200)
    new = m.transform(centers[new_y] + rng.normal(size=(200, 10)))
    assert KNeighborsClassifier(5).fit(m.embedding_, y).score(new, new_y) > 0.97


def test_estimator_api(digits):
    X = digits[0][:100]
    m = kanok.UMAP(n_neighbors=5, n_components=3, random_state=0)
    assert clone(m).get_params() == m.get_params()
    assert m.fit(X) is m
    assert list(m.get_feature_names_out()) == ["umap0", "umap1", "umap2"]
    assert m.n_features_in_ == 64
    g = m.graph_
    assert g.shape == (100, 100) and abs(g - g.T).max() < 1e-12


@pytest.mark.parametrize(
    "params",
    [
        dict(n_neighbors=1),
        dict(n_components=0),
        dict(metric="manhattan"),
        dict(init="nope"),
        dict(init=np.zeros((2, 2))),
        dict(min_dist=2.0),
        dict(learning_rate=0.0),
    ],
)
def test_bad_parameters(digits, params):
    with pytest.raises(ValueError):
        kanok.UMAP(**params).fit(digits[0][:50])


def test_bad_input():
    with pytest.raises(ValueError):
        kanok.UMAP().fit(np.full((10, 2), np.nan))
    with pytest.raises(ValueError):
        kanok.UMAP().fit(np.ones((2, 2)))


# Against umap-learn ---------------------------------------------------------


@pytest.fixture(scope="module")
def umap_learn():
    return pytest.importorskip("umap.umap_")


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("k", [5, 15, 40])
def test_graph_matches_umap_learn(umap_learn, digits, metric, k):
    """Same exact neighbors in: same bandwidths and the same graph out.

    Noise breaks digits' many distance ties, where the choice of neighbors is arbitrary.
    """
    X = digits[0][:800] + np.random.default_rng(0).normal(scale=1e-2, size=(800, 64))
    ours = kanok.UMAP(n_neighbors=k, metric=metric, n_epochs=1).fit(X)
    d, ids = NearestNeighbors(n_neighbors=k, metric=metric).fit(X).kneighbors(X)
    d[:, 0] = 0.0
    graph, sigmas, rhos = umap_learn.fuzzy_simplicial_set(
        X, k, np.random.RandomState(0), metric, knn_indices=ids, knn_dists=d.astype(np.float32)
    )
    # umap-learn works in float32 and stops its search at 1e-5.
    np.testing.assert_allclose(ours._model.rhos, rhos, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(ours._model.sigmas, sigmas, rtol=1e-3)
    np.testing.assert_allclose(ours.graph_.toarray(), graph.toarray(), atol=1e-3)


@pytest.mark.parametrize("min_dist, spread", [(0.1, 1.0), (0.0, 1.0), (0.5, 2.0), (0.9, 1.0)])
def test_curve_matches_umap_learn(umap_learn, digits, min_dist, spread):
    ours = kanok.UMAP(min_dist=min_dist, spread=spread, n_epochs=1).fit(digits[0][:60])
    np.testing.assert_allclose(ours._model.ab, umap_learn.find_ab_params(spread, min_dist), rtol=1e-5)


def test_quality_matches_umap_learn(umap_learn, digits):
    X, y = digits
    X, y = X[:1000], y[:1000]

    def scores(make):
        maps = [make(seed).fit_transform(X) for seed in range(3)]
        return np.mean([[trustworthiness(X, Y, n_neighbors=15), label_accuracy(Y, y)] for Y in maps], axis=0)

    ours = scores(lambda s: kanok.UMAP(random_state=s))
    theirs = scores(lambda s: umap_learn.UMAP(random_state=s, n_jobs=1))
    assert ours[0] > theirs[0] - 0.005
    assert ours[1] > theirs[1] - 0.01
