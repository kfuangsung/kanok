import numpy as np
import pytest

import kanok


def recall(found, truth):
    return np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)])


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    return rng.standard_normal((5000, 32)).astype(np.float32), rng.standard_normal((200, 32)).astype(np.float32)


@pytest.fixture(scope="module")
def index(data):
    hnsw = kanok.HNSW(dim=32)
    hnsw.add(data[0])
    return hnsw


def test_recall_vs_brute_force(data, index):
    x, q = data
    truth, _ = kanok.CosineIndex(x).search(q, 10)
    found, _ = index.search(q, 10, ef=100)
    assert recall(found, truth) >= 0.95


def test_higher_ef_does_not_hurt_recall(data, index):
    x, q = data
    truth, _ = kanok.CosineIndex(x).search(q, 10)
    low = recall(index.search(q, 10, ef=10)[0], truth)
    high = recall(index.search(q, 10, ef=200)[0], truth)
    assert high >= low


def test_scores_are_cosine(data, index):
    x, q = data
    idx, scores = index.search(q[0], 5)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    qn = q[0] / np.linalg.norm(q[0])
    np.testing.assert_allclose(scores, xn[idx] @ qn, atol=1e-5)
    assert np.all(np.diff(scores) <= 0)


def test_reproducible_with_seed(data):
    x, q = data
    results = []
    for _ in range(2):
        h = kanok.HNSW(dim=32, m=8, ef_construction=50, seed=7)
        h.add(x[:1000])
        results.append(h.search(q, 5, ef=20)[0])
    np.testing.assert_array_equal(*results)


def test_small_and_errors():
    h = kanok.HNSW(dim=2)
    idx, scores = h.search([1.0, 0.0], 3)
    assert idx.shape == (0,)
    h.add([[1.0, 0.0], [0.0, 1.0]])
    assert len(h) == 2 and h.dim == 2
    with pytest.raises(ValueError, match="dimension mismatch"):
        h.search([1.0, 0.0, 0.0], 1)
    with pytest.raises(ValueError):
        kanok.HNSW(dim=0)
    with pytest.raises(ValueError):
        kanok.HNSW(dim=4, m=1)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_metrics_and_parallel_build(data, metric):
    x, q = data
    x = x * np.linspace(0.5, 3, len(x), dtype=np.float32)[:, None]
    if metric == "euclidean":
        dist = np.linalg.norm(x[None] - q[:, None], axis=2)
        truth = np.argsort(dist, axis=1)[:, :10]
    else:
        truth, _ = kanok.CosineIndex(x).search(q, 10)
    for parallel in (False, True):
        hnsw = kanok.HNSW(dim=32, metric=metric)
        hnsw.add(x, parallel=parallel)
        found, scores = hnsw.search(q, 10, ef=200)
        assert recall(found, truth) >= 0.95
        if metric == "euclidean":
            np.testing.assert_allclose(scores, np.take_along_axis(dist, found, axis=1), rtol=1e-4)
            assert (np.diff(scores, axis=1) >= 0).all()


def test_metric_default_and_errors(data):
    x, q = data
    a, b = kanok.HNSW(dim=32), kanok.HNSW(dim=32, metric="cosine")
    a.add(x[:500])
    b.add(x[:500])
    np.testing.assert_array_equal(a.search(q, 5)[1], b.search(q, 5)[1])
    with pytest.raises(ValueError):
        kanok.HNSW(dim=4, metric="manhattan")
