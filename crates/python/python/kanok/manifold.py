"""Maps of high-dimensional data, computed in Rust.

``TSNE`` has scikit-learn's parameters, defaults and optimizer; ``UMAP`` has
umap-learn's parameters and defaults, for the subset listed there.
"""

from __future__ import annotations

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_device, _check_X, _seed

__all__ = ["TSNE", "UMAP"]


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
        """Computes the map.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: ignored, present for scikit-learn pipelines.

        Returns:
            The estimator itself, with ``embedding_``, ``kl_divergence_``, ``n_iter_``
            and ``learning_rate_`` set.
        """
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
        """``tsne0``, ``tsne1``, ... for the columns of the map."""
        self._check_is_fitted()
        return np.asarray([f"tsne{i}" for i in range(self.embedding_.shape[1])], dtype=object)


class UMAP(_BaseEstimator):
    """UMAP: a map that keeps each row's neighbors close, and can place new rows.

    Follows umap-learn's defaults and its classic layout. Rows beyond 10,000 get
    their neighbors from an approximate index (HNSW).

    Args:
        n_neighbors: neighborhood size, counting the row itself; small values show
            fine detail, large ones the overall shape.
        n_components: dimensions of the map.
        metric: ``"euclidean"`` or ``"cosine"``.
        n_epochs: passes over the neighbor graph; ``None`` means 500 up to 10,000
            rows and 200 above.
        learning_rate: initial step size.
        init: ``"spectral"``, ``"pca"``, ``"random"`` or an ``(n_samples,
            n_components)`` array.
        min_dist: how close points may lie in the map.
        spread: scale of the map; at least ``min_dist``.
        negative_sample_rate: random pushes per pull.
        random_state: seed. With ``None`` all threads move points at once, which is
            faster and not reproducible; with a seed one thread does.
        transform_seed: seed for ``transform``.
        device: ``"cpu"``, or ``"cuda"`` to find the neighbors on the GPU, exactly for any
            number of rows (needs ``kanok-gpu``). The rest stays on the CPU.
    """

    _fitted_attr = "embedding_"
    _requires_y = False

    def __init__(
        self,
        n_neighbors: int = 15,
        n_components: int = 2,
        *,
        metric: str = "euclidean",
        n_epochs: int | None = None,
        learning_rate: float = 1.0,
        init="spectral",
        min_dist: float = 0.1,
        spread: float = 1.0,
        negative_sample_rate: int = 5,
        random_state=None,
        transform_seed: int = 42,
        device: str = "cpu",
    ):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.metric = metric
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.init = init
        self.min_dist = min_dist
        self.spread = spread
        self.negative_sample_rate = negative_sample_rate
        self.random_state = random_state
        self.transform_seed = transform_seed
        self.device = device

    def fit(self, X, y=None):
        """Computes the map.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: ignored, present for scikit-learn pipelines.

        Returns:
            The estimator itself, with ``embedding_`` and ``graph_`` set.
        """
        gpu = _check_device(self.device)
        X = _check_X(X)
        named = isinstance(self.init, str)
        neighbors = None
        # Below 3 rows there is nothing to search, and the fit says what is wrong.
        if gpu and len(X) >= 3:
            # One more than needed, as a row finds itself.
            k = min(max(int(self.n_neighbors), 2), len(X))
            neighbors = gpu.knn(X, k, metric=self.metric)
        self._model = _kanok.umap_fit(
            X,
            n_neighbors=int(self.n_neighbors),
            n_components=int(self.n_components),
            metric=self.metric,
            n_epochs=None if self.n_epochs is None else int(self.n_epochs),
            learning_rate=float(self.learning_rate),
            init=self.init if named else "spectral",
            init_array=None if named else _check_X(self.init),
            min_dist=float(self.min_dist),
            spread=float(self.spread),
            negative_sample_rate=int(self.negative_sample_rate),
            random_state=_seed(self.random_state),
            reproducible=self.random_state is not None,
            transform_seed=_seed(self.transform_seed),
            neighbors=neighbors,
        )
        self.embedding_ = self._model.embedding
        self.n_features_in_ = X.shape[1]
        return self

    def fit_transform(self, X, y=None) -> np.ndarray:
        """Fit and return the map, shape ``(n_samples, n_components)``."""
        return self.fit(X, y).embedding_

    def transform(self, X) -> np.ndarray:
        """Place new rows on the fitted map (the fitted ``X`` gives ``embedding_``)."""
        self._check_is_fitted()
        return self._model.transform(_check_X(X))

    @property
    def graph_(self):
        """The fuzzy neighbor graph as a SciPy CSR matrix (needs SciPy)."""
        self._check_is_fitted()
        from scipy.sparse import csr_matrix

        n = len(self.embedding_)
        return csr_matrix(self._model.graph(), shape=(n, n))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """``umap0``, ``umap1``, ... for the columns of the map."""
        self._check_is_fitted()
        return np.asarray([f"umap{i}" for i in range(self.embedding_.shape[1])], dtype=object)
