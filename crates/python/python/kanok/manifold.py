"""Maps of high-dimensional data, computed in Rust.

``TSNE`` has scikit-learn's parameters, defaults and optimizer.
"""

from __future__ import annotations

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_X, _seed

__all__ = ["TSNE"]


class TSNE(_BaseEstimator):
    """t-SNE: a map in which similar rows lie close together.

    Like scikit-learn's, it has no ``transform``: the map holds only the rows
    it was fitted on. Distances between far-apart groups carry little meaning.

    Args:
        n_components: dimensions of the map (default 2; at most 3 with Barnes–Hut).
        perplexity: roughly how many neighbors each row has; below ``n_samples``.
        early_exaggeration: factor on the similarities in the first 250 iterations.
        learning_rate: step size, or ``"auto"`` for ``max(n / early_exaggeration / 4, 50)``.
        max_iter: total iterations, at least 250.
        n_iter_without_progress: stop after this many iterations without improvement.
        min_grad_norm: stop when the gradient norm falls to this.
        metric: ``"euclidean"`` or ``"cosine"``.
        init: ``"pca"``, ``"random"`` or an ``(n_samples, n_components)`` array.
        random_state: seed; ``None`` draws from NumPy's RNG.
        method: ``"barnes_hut"`` (approximate, fast) or ``"exact"`` (``O(n²)``).
        angle: Barnes–Hut accuracy in ``[0, 1]``; smaller is more exact and slower.
    """

    _fitted_attr = "embedding_"
    _requires_y = False

    def __init__(
        self,
        n_components: int = 2,
        *,
        perplexity: float = 30.0,
        early_exaggeration: float = 12.0,
        learning_rate="auto",
        max_iter: int = 1000,
        n_iter_without_progress: int = 300,
        min_grad_norm: float = 1e-7,
        metric: str = "euclidean",
        init="pca",
        random_state=None,
        method: str = "barnes_hut",
        angle: float = 0.5,
    ):
        self.n_components = n_components
        self.perplexity = perplexity
        self.early_exaggeration = early_exaggeration
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.n_iter_without_progress = n_iter_without_progress
        self.min_grad_norm = min_grad_norm
        self.metric = metric
        self.init = init
        self.random_state = random_state
        self.method = method
        self.angle = angle

    def fit(self, X, y=None):
        X = _check_X(X)
        if isinstance(self.learning_rate, str):
            if self.learning_rate != "auto":
                raise ValueError(f"learning_rate must be 'auto' or a number, got {self.learning_rate!r}")
            rate = None
        else:
            rate = float(self.learning_rate)
        named = isinstance(self.init, str)
        fitted = _kanok.tsne_fit(
            X,
            n_components=int(self.n_components),
            perplexity=float(self.perplexity),
            early_exaggeration=float(self.early_exaggeration),
            learning_rate=rate,
            max_iter=int(self.max_iter),
            n_iter_without_progress=int(self.n_iter_without_progress),
            min_grad_norm=float(self.min_grad_norm),
            metric=self.metric,
            init=self.init if named else "pca",
            init_array=None if named else _check_X(self.init),
            method=self.method,
            angle=float(self.angle),
            random_state=_seed(self.random_state),
        )
        self.embedding_ = fitted["embedding"]
        self.kl_divergence_ = fitted["kl_divergence"]
        self.n_iter_ = fitted["n_iter"]
        self.learning_rate_ = fitted["learning_rate"]
        self.n_features_in_ = X.shape[1]
        return self

    def fit_transform(self, X, y=None) -> np.ndarray:
        """Fit and return the map, shape ``(n_samples, n_components)``."""
        return self.fit(X, y).embedding_

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        self._check_is_fitted()
        return np.asarray([f"tsne{i}" for i in range(self.embedding_.shape[1])], dtype=object)
