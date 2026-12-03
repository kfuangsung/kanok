"""kanok.KMeans against scikit-learn's KMeans.

From the same explicit starting centers both run the same Lloyd iterations,
so labels, centers, inertia and iteration counts must agree. k-means++ and
random starts draw different random numbers, so those are compared on the
quality of the best of several runs.
"""

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone  # noqa: E402
from sklearn.cluster import KMeans as SKKMeans  # noqa: E402
from sklearn.datasets import make_blobs  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import kanok  # noqa: E402
from kanok.linear_model import NotFittedError  # noqa: E402


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=5000, centers=6, n_features=10, cluster_std=3.0, random_state=0)
    return X, y


def assert_same(ours, ref):
    np.testing.assert_array_equal(ours.labels_, ref.labels_)
    np.testing.assert_allclose(ours.cluster_centers_, ref.cluster_centers_, rtol=1e-10, atol=1e-10)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-10)
    assert ours.n_iter_ == ref.n_iter_


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("max_iter", [300, 3])
def test_same_start_same_result(blobs, weighted, max_iter):
    X, _ = blobs
    rng = np.random.RandomState(1)
    init = X[rng.choice(len(X), 6, replace=False)]
    sw = rng.uniform(0.5, 2.0, len(X)) if weighted else None
    ours = kanok.KMeans(6, init=init, max_iter=max_iter).fit(X, sample_weight=sw)
    ref = SKKMeans(6, init=init, n_init=1, max_iter=max_iter).fit(X, sample_weight=sw)
    assert_same(ours, ref)
    np.testing.assert_array_equal(ours.predict(X[:100]), ref.predict(X[:100]))
    np.testing.assert_allclose(ours.transform(X[:100]), ref.transform(X[:100]), rtol=1e-10)
    assert ours.score(X) == pytest.approx(ref.score(X), rel=1e-10)


def test_empty_cluster_relocation():
    X, _ = make_blobs(n_samples=300, centers=3, random_state=2)
    init = np.vstack([X[:2], [[1e4, 1e4]]])  # the third center attracts nothing
    ours = kanok.KMeans(3, init=init).fit(X)
    ref = SKKMeans(3, init=init, n_init=1).fit(X)
    assert_same(ours, ref)
    assert len(set(ours.labels_)) == 3


def test_tol_zero_and_float32():
    X, _ = make_blobs(n_samples=1000, centers=4, random_state=3)
    init = X[:4]
    assert_same(kanok.KMeans(4, init=init, tol=0.0).fit(X), SKKMeans(4, init=init, n_init=1, tol=0.0).fit(X))
    ours = kanok.KMeans(4, init=init).fit(X.astype(np.float32))  # computed in float64
    assert ours.cluster_centers_.dtype == np.float64


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_seeded_runs_as_good_as_sklearn(blobs, init):
    X, y = blobs
    ours = kanok.KMeans(6, init=init, n_init=10, random_state=0).fit(X)
    ref = SKKMeans(6, init=init, n_init=10, random_state=0).fit(X)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=0.01)
    assert adjusted_rand_score(ours.labels_, ref.labels_) > 0.99
    again = kanok.KMeans(6, init=init, n_init=10, random_state=0).fit(X)
    np.testing.assert_array_equal(again.labels_, ours.labels_)


def test_separated_blobs_are_recovered():
    X, y = make_blobs(n_samples=600, centers=5, cluster_std=0.5, random_state=4)
    labels = kanok.KMeans(5, random_state=0).fit_predict(X)
    assert adjusted_rand_score(y, labels) == 1.0


def test_interop(blobs):
    X, _ = blobs
    model = kanok.KMeans(4, random_state=0)
    assert repr(model) == "KMeans(n_clusters=4, random_state=0)"
    assert clone(model).get_params() == model.get_params()
    fitted = model.fit(X)
    assert fitted.transform(X).shape == (len(X), 4)
    assert list(fitted.get_feature_names_out()) == ["kmeans0", "kmeans1", "kmeans2", "kmeans3"]
    pipe = make_pipeline(StandardScaler(), kanok.KMeans(6, random_state=0)).fit(X)
    assert pipe.predict(X).shape == (len(X),)
    search = GridSearchCV(kanok.KMeans(random_state=0), {"n_clusters": [2, 6]}, cv=3).fit(X)
    assert search.best_params_ == {"n_clusters": 6}  # score is -inertia


def test_errors(blobs):
    X, _ = blobs
    with pytest.raises(NotFittedError):
        kanok.KMeans().predict(X)
    with pytest.raises(ValueError, match="n_clusters"):
        kanok.KMeans(10).fit(X[:5])
    with pytest.raises(ValueError, match="init"):
        kanok.KMeans(2, init="best").fit(X)
    with pytest.raises(ValueError, match="init"):
        kanok.KMeans(2, init=X[:3]).fit(X)
    with pytest.raises(ValueError, match="n_init"):
        kanok.KMeans(2, n_init=0).fit(X)
    with pytest.raises(ValueError, match="NaN"):
        kanok.KMeans(2).fit(np.where(X > 5, np.nan, X))
    with pytest.raises(ValueError, match="features"):
        kanok.KMeans(2, random_state=0).fit(X).predict(X[:, :3])


def test_device():
    X = np.arange(20.0).reshape(10, 2)
    with pytest.raises(ValueError, match="device"):
        kanok.KMeans(2, device="tpu").fit(X)
    try:
        import kanok_gpu  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pip install kanok-gpu"):
            kanok.KMeans(2, device="cuda").fit(X)
