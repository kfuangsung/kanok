import os

import numpy as np
import pytest

import kanok_gpu

kanok = pytest.importorskip("kanok")

if not kanok_gpu.is_available():
    if os.environ.get("KANOK_GPU_REQUIRED"):
        raise RuntimeError("KANOK_GPU_REQUIRED is set, but no GPU is usable")
    pytest.skip("no usable GPU", allow_module_level=True)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    return rng.standard_normal((20_000, 48), dtype=np.float32), rng.standard_normal((300, 48), dtype=np.float32)


def test_gemm():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((100, 70)), rng.standard_normal((70, 333))
    np.testing.assert_allclose(kanok_gpu.gemm(a, b), a @ b, atol=1e-4)
    with pytest.raises(ValueError):
        kanok_gpu.gemm(a, a)


@pytest.mark.parametrize("k", [1, 10, 500])
def test_cosine_matches_kanok(data, k):
    x, q = data
    cpu, gpu = kanok.CosineIndex(x), kanok.CosineIndex(x, device="cuda")
    assert isinstance(gpu, kanok_gpu.CosineIndex) and len(gpu) == len(x) and gpu.dim == 48
    for queries in (q, q[0], x[:5]):
        ids, scores = gpu.search(queries, k)
        want_ids, want = cpu.search(queries, k)
        np.testing.assert_allclose(scores, want, atol=1e-6)
        # The CPU's batch search rounds differently, so rows with nearly equal scores may swap.
        for a, b, w in zip(np.atleast_2d(ids), np.atleast_2d(want_ids), np.atleast_2d(want)):
            swapped = np.flatnonzero(a != b)
            gaps = np.abs(w[:, None] - w[None]) + np.eye(len(w))
            assert all(gaps[i].min() < 1e-6 or i == len(w) - 1 for i in swapped)
        assert ids.dtype == want_ids.dtype and scores.dtype == want.dtype and ids.shape == want_ids.shape


def test_euclidean_matches_numpy(data):
    x, q = data
    index = kanok_gpu.FlatIndex(48, "euclidean")
    index.add(x[:5_000])
    index.add(x[5_000:])
    ids, dist = index.search(q, 10)
    exact = np.linalg.norm(x[None].astype(float) - q[:50, None], axis=2)
    np.testing.assert_array_equal(ids[:50], np.argsort(exact, axis=1)[:, :10])
    np.testing.assert_allclose(dist[:50], np.sort(exact, axis=1)[:, :10], rtol=1e-5)


def test_errors(data):
    x, _ = data
    with pytest.raises(ValueError):
        kanok.CosineIndex(x, device="tpu")
    with pytest.raises(ValueError):
        kanok_gpu.FlatIndex(4, "manhattan")
    index = kanok.CosineIndex(x, device="cuda")
    with pytest.raises(ValueError):
        index.search(np.zeros(3), 1)
    with pytest.raises(ValueError):
        index.add(np.full((1, 48), np.nan))
    with pytest.raises(ValueError):
        kanok.CosineIndex(x[0], device="cuda")
