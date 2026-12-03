"""K-means clustering with scikit-learn's API and algorithm, computed in Rust.

From the same starting centers, ``KMeans`` follows scikit-learn's Lloyd
iterations step by step (same tolerance, empty-cluster handling and stopping
rule), so the labels, centers and iteration count agree. The k-means++ and
random starts use a different random stream, so those runs agree
statistically.
"""

from __future__ import annotations

import numbers

import numpy as np

from kanok import _kanok
from kanok._base import (
    _BaseEstimator,
    _check_device,
    _check_sample_weight,
    _check_X,
    _seed,
    _TransformerMixin,
)

__all__ = ["KMeans"]


class KMeans(_TransformerMixin, _BaseEstimator):
    """K-means clustering (Lloyd's algorithm).

    Args:
        n_clusters: number of clusters (default 8).
        init: ``"k-means++"`` (default), ``"random"``, or an array of starting
            centers ``(n_clusters, n_features)``.
        n_init: runs from different starts, keeping the lowest inertia;
            ``"auto"`` (default) is 1 for k-means++ and arrays, 10 for random.
        max_iter: most iterations per run (default 300).
        tol: stop when the centers move less than this, relative to the mean
            feature variance (default 1e-4).
        random_state: seed; ``None`` draws one from NumPy's global RNG.
        device: ``"cpu"``, or ``"cuda"`` to fit on the GPU (needs ``kanok-gpu``; the
            other methods stay on the CPU). From the same starting centers the fit is the
            same; k-means++ may pick others, as its distances are rounded to float32.
    """

    _estimator_type = "clusterer"
    _requires_y = False
    _fitted_attr = "_model"

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        init="k-means++",
        n_init="auto",
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state=None,
        device: str = "cpu",
    ):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.device = device

    def fit(self, X, y=None, sample_weight=None):
        """Finds the centers.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: ignored, present for scikit-learn pipelines.
            sample_weight: weight of each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``cluster_centers_``, ``labels_``, ``inertia_``
            and ``n_iter_`` set.
        """
        gpu = _check_device(self.device)
        X = _check_X(X)
        init = self.init
        if not isinstance(init, str):
            init = np.asarray(init, dtype=np.float64)
        if self.n_init == "auto":
            n_init = None
        elif isinstance(self.n_init, numbers.Integral) and self.n_init >= 1:
            n_init = int(self.n_init)
        else:
            raise ValueError(f'n_init must be "auto" or an int >= 1, got {self.n_init!r}')
        model = (gpu or _kanok).kmeans_fit(
            X,
            n_clusters=int(self.n_clusters),
            init=init,
            n_init=n_init,
            max_iter=int(self.max_iter),
            tol=float(self.tol),
            random_state=_seed(self.random_state),
            sample_weight=_check_sample_weight(sample_weight, X.shape[0]),
        )
        if gpu:
            model = _kanok.KMeansModel(*model)
        self._model = model
        self.cluster_centers_ = model.centers
        self.labels_ = model.labels
        self.inertia_ = model.inertia
        self.n_iter_ = model.n_iter
        self.n_features_in_ = X.shape[1]
        self._n_features_out = self.cluster_centers_.shape[0]
        return self

    def _X(self, X) -> np.ndarray:
        self._check_is_fitted()
        return _check_X(X, self.n_features_in_)

    def predict(self, X) -> np.ndarray:
        """Index of the nearest center for each sample."""
        X = self._X(X)
        return self._model.predict(X)

    def fit_predict(self, X, y=None, sample_weight=None) -> np.ndarray:
        """Fits to ``X`` and returns ``labels_``."""
        return self.fit(X, sample_weight=sample_weight).labels_

    def transform(self, X) -> np.ndarray:
        """Euclidean distance to every center, shape ``(n_samples, n_clusters)``."""
        X = self._X(X)
        return self._model.transform(X)

    def fit_transform(self, X, y=None, sample_weight=None) -> np.ndarray:
        """Fits to ``X`` and returns its distances to the centers, as ``transform`` does."""
        return self.fit(X, sample_weight=sample_weight).transform(X)

    def score(self, X, y=None, sample_weight=None) -> float:
        """Minus the inertia of ``X`` (higher is better)."""
        X = self._X(X)
        return self._model.score(X, _check_sample_weight(sample_weight, X.shape[0]))
