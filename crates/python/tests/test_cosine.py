import numpy as np
import pytest

import kanok


def numpy_top_k(data, queries, k):
    d = data / np.linalg.norm(data, axis=1, keepdims=True)
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    sims = q @ d.T
    idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(sims, idx, axis=1)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    return rng.standard_normal((5000, 64)).astype(np.float32), rng.standard_normal((20, 64)).astype(np.float32)


def test_matches_numpy_batch(data):
    x, q = data
    idx, scores = kanok.CosineIndex(x).search(q, 10)
    ref_idx, ref_scores = numpy_top_k(x.astype(np.float64), q.astype(np.float64), 10)
    assert idx.shape == scores.shape == (20, 10)
    assert scores.dtype == np.float32
    np.testing.assert_array_equal(idx, ref_idx)
    np.testing.assert_allclose(scores, ref_scores, atol=1e-5)


def test_single_query_matches_batch(data):
    x, q = data
    index = kanok.CosineIndex(x)
    bidx, bscores = index.search(q, 5)
    idx, scores = index.search(q[3], 5)
    assert idx.shape == (5,)
    np.testing.assert_array_equal(idx, bidx[3])
    # One query uses a dot product per row, a batch uses GEMM: float32 rounding
    # differs in the last bit.
    np.testing.assert_allclose(scores, bscores[3], atol=1e-6)


def test_accepts_float64_and_lists_and_add():
    index = kanok.CosineIndex(np.array([[1.0, 0.0]]))  # float64 is cast
    index.add([[0.0, 1.0], [1.0, 1.0]])
    assert len(index) == 3 and index.dim == 2
    idx, scores = index.search([0.0, 2.0], 10)  # k capped at len
    assert idx.tolist()[0] == 1 and len(idx) == 3
    assert scores[0] == pytest.approx(1.0)


def test_rejects_bad_shapes():
    index = kanok.CosineIndex(np.ones((3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.search(np.ones(3, dtype=np.float32), 1)
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.add(np.ones((2, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="1-D"):
        index.search(np.ones((1, 1, 4), dtype=np.float32), 1)


def test_device():
    x = np.eye(3, dtype=np.float32)
    assert len(kanok.CosineIndex(x, device="cpu")) == 3
    with pytest.raises(ValueError, match="device"):
        kanok.CosineIndex(x, device="tpu")
    try:
        import kanok_gpu  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pip install kanok-gpu"):
            kanok.CosineIndex(x, device="cuda")
