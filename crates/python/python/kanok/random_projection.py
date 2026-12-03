"""Random projections with scikit-learn's API, computed in Rust.

Same matrices as scikit-learn's ``GaussianRandomProjection`` and
``SparseRandomProjection`` (same distributions, densities and scaling) and
the same Johnson–Lindenstrauss rule for ``n_components="auto"``. The random
draws differ, so the matrices agree in distribution, not entry by entry.
"""

from __future__ import annotations

import numbers
import warnings

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_X, _seed, _TransformerMixin

__all__ = ["GaussianRandomProjection", "SparseRandomProjection", "johnson_lindenstrauss_min_dim"]


def johnson_lindenstrauss_min_dim(n_samples, *, eps=0.1):
    """Smallest safe target dimension: ``4 ln n / (eps²/2 − eps³/3)``, rounded down.

    Accepts arrays like scikit-learn's function of the same name.
    """
    eps = np.asarray(eps)
    n_samples = np.asarray(n_samples)
    if np.any(eps <= 0.0) or np.any(eps >= 1):
        raise ValueError(f"The JL bound is defined for eps in ]0, 1[, got {eps!r}")
    if np.any(n_samples <= 0):
        raise ValueError(f"The JL bound is defined for n_samples greater than zero, got {n_samples!r}")
    denominator = (eps**2 / 2) - (eps**3 / 3)
    return (4 * np.log(n_samples) / denominator).astype(np.int64)


class _BaseRandomProjection(_TransformerMixin, _BaseEstimator):
    _fitted_attr = "_projection"
    _sparse = False

    def fit(self, X, y=None):
        """Draws the matrix for data shaped like ``X``.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: ignored, present for scikit-learn pipelines.

        Returns:
            The estimator itself, with ``n_components_`` and ``components_`` set.
        """
        X = _check_X(X)
        k = self.n_components
        if k == "auto":
            count = None
        elif isinstance(k, numbers.Integral) and not isinstance(k, bool) and k >= 1:
            count = int(k)
            if count > X.shape[1]:
                warnings.warn(
                    f"The number of components is higher than the number of features: "
                    f"n_features < n_components ({X.shape[1]} < {count}). "
                    "The dimensionality of the problem will not be reduced.",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            raise ValueError(f'n_components must be "auto" or an int >= 1, got {k!r}')
        density = getattr(self, "density", "auto")
        self._projection = _kanok.random_projection_fit(
            X,
            sparse=self._sparse,
            n_components=count,
            eps=float(self.eps),
            density=None if density == "auto" else float(density),
            random_state=_seed(self.random_state),
        )
        self.n_components_ = self._projection.n_components
        self.n_features_in_ = X.shape[1]
        self._n_features_out = self.n_components_
        return self

    def transform(self, X) -> np.ndarray:
        """``X @ components_.T``, shape ``(n_samples, n_components_)``."""
        self._check_is_fitted()
        return self._projection.transform(_check_X(X, self.n_features_in_))


class GaussianRandomProjection(_BaseRandomProjection):
    """Projection with a dense matrix of ``N(0, 1/n_components)`` entries.

    Args:
        n_components: target dimension, or ``"auto"`` for the
            Johnson–Lindenstrauss bound given ``eps`` and the number of samples.
        eps: allowed distortion of squared distances for ``"auto"`` (default 0.1).
        random_state: seed; ``None`` draws from NumPy's global RNG.
    """

    def __init__(self, n_components="auto", *, eps: float = 0.1, random_state=None):
        self.n_components = n_components
        self.eps = eps
        self.random_state = random_state

    @property
    def components_(self) -> np.ndarray:
        """The projection matrix, ``(n_components_, n_features)``."""
        self._check_is_fitted()
        return self._projection.dense()


class SparseRandomProjection(_BaseRandomProjection):
    """Projection with a sparse matrix of ``±sqrt(1/density)/sqrt(n_components)`` entries.

    Args:
        density: fraction of nonzero entries in ``(0, 1]``, or ``"auto"``
            (default) for ``1/sqrt(n_features)``.

    ``n_components``, ``eps`` and ``random_state`` are those of
    :class:`kanok.GaussianRandomProjection`.
    """

    _sparse = True

    def __init__(self, n_components="auto", *, density="auto", eps: float = 0.1, random_state=None):
        self.n_components = n_components
        self.density = density
        self.eps = eps
        self.random_state = random_state

    def fit(self, X, y=None):
        """Draws the matrix for data shaped like ``X``.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: ignored, present for scikit-learn pipelines.

        Returns:
            The estimator itself, with ``n_components_``, ``components_`` and ``density_`` set.
        """
        if self.density != "auto" and not (isinstance(self.density, numbers.Real) and 0 < self.density <= 1):
            raise ValueError(f'density must be "auto" or in (0, 1], got {self.density!r}')
        super().fit(X, y)
        self.density_ = self._projection.density
        return self

    @property
    def components_(self):
        """The matrix as a SciPy CSR matrix (a dense array if SciPy isn't installed)."""
        self._check_is_fitted()
        try:
            from scipy.sparse import csr_matrix
        except ImportError:
            return self._projection.dense()
        data, indices, indptr, shape = self._projection.csr()
        return csr_matrix((data, indices, indptr), shape=shape)
