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


def test_kmeans_matches_kanok(data):
    x, _ = data
    w = np.random.default_rng(2).random(len(x))
    for weight in (None, w):
        for init in (x[:30].astype(float), x[:200].astype(float)):
            args = dict(n_clusters=len(init), init=init, max_iter=20, tol=0)
            cpu = kanok.KMeans(**args).fit(x, sample_weight=weight)
            gpu = kanok.KMeans(**args, device="cuda").fit(x, sample_weight=weight)
            np.testing.assert_array_equal(cpu.labels_, gpu.labels_)
            np.testing.assert_allclose(cpu.cluster_centers_, gpu.cluster_centers_, atol=1e-10)
            assert cpu.n_iter_ == gpu.n_iter_
            np.testing.assert_array_equal(gpu.predict(x[:100]), cpu.predict(x[:100]))
            assert gpu.transform(x[:10]).shape == (10, len(init))
    for init in ("k-means++", "random"):
        cpu = kanok.KMeans(20, init=init, random_state=0).fit(x)
        gpu = kanok.KMeans(20, init=init, random_state=0, device="cuda").fit(x)
        assert gpu.inertia_ == pytest.approx(cpu.inertia_, rel=0.01)


def test_pca_matches_kanok(data):
    rng = np.random.default_rng(3)
    for shape in ((3_000, 200), (300, 2_000)):
        x = rng.standard_normal(shape) * 0.9 ** np.arange(shape[1]) + 2
        cpu = kanok.PCA(10, svd_solver="full", whiten=True).fit(x)
        gpu = kanok.PCA(10, whiten=True, random_state=0, device="cuda").fit(x)
        np.testing.assert_allclose(gpu.singular_values_, cpu.singular_values_, rtol=1e-4)
        np.testing.assert_allclose(gpu.components_, cpu.components_, atol=1e-2)
        np.testing.assert_allclose(gpu.explained_variance_ratio_, cpu.explained_variance_ratio_, rtol=1e-3)
        assert gpu.noise_variance_ == pytest.approx(cpu.noise_variance_, rel=1e-3)
        assert gpu.transform(x).shape == (shape[0], 10)
    with pytest.raises(ValueError, match="randomized"):
        kanok.PCA(2, svd_solver="full", device="cuda").fit(x)
    with pytest.raises(ValueError):
        kanok.PCA(0.5, device="cuda").fit(x)


def test_knn_matches_numpy(data):
    x = data[0][:2_000].astype(float)
    sq = np.add.outer((x**2).sum(1), (x**2).sum(1)) - 2 * x @ x.T
    ids = kanok_gpu.knn(x, 6)
    assert ids.dtype == np.uint32
    np.testing.assert_array_equal(ids[:, 0], np.arange(len(x)))
    np.testing.assert_array_equal(ids, np.argsort(sq, axis=1)[:, :6])
    with pytest.raises(ValueError):
        kanok_gpu.knn(x, 6, metric="manhattan")
    with pytest.raises(ValueError):
        kanok_gpu.knn(x, 0)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_umap_matches_kanok(data, metric):
    # Up to 10,000 rows the CPU's neighbors are exact too, so the maps are the same.
    x = data[0][:3_000].astype(float)
    args = dict(metric=metric, n_epochs=20, random_state=0)
    cpu, gpu = kanok.UMAP(**args).fit(x), kanok.UMAP(**args, device="cuda").fit(x)
    np.testing.assert_array_equal(cpu.embedding_, gpu.embedding_)
    np.testing.assert_array_equal(cpu.transform(x[:20] + 0.01), gpu.transform(x[:20] + 0.01))


def test_umap_large_and_invalid(data):
    x, _ = data
    gpu = kanok.UMAP(n_epochs=5, random_state=0, device="cuda").fit(x)
    assert gpu.embedding_.shape == (len(x), 2)
    assert gpu.transform(x[:7] + 0.01).shape == (7, 2)
    for bad in (np.zeros((2, 3)), np.full((10, 3), np.nan)):
        with pytest.raises(ValueError):
            kanok.UMAP(device="cuda").fit(bad)
    with pytest.raises(ValueError, match="zeros"):
        kanok.UMAP(metric="cosine", device="cuda").fit(np.vstack([np.zeros(3), np.eye(3), np.ones(3)]))
    assert kanok.UMAP(n_neighbors=30, n_epochs=5, device="cuda").fit(x[:5]).embedding_.shape == (5, 2)
    duplicates = np.repeat(x[:20], 30, axis=0)
    assert np.isfinite(kanok.UMAP(n_epochs=5, device="cuda").fit(duplicates).embedding_).all()
