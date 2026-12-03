"""Principal component analysis with scikit-learn's API, fitted in Rust.

``PCA`` reproduces scikit-learn's solvers (``"full"``, ``"covariance_eigh"``,
``"randomized"``, and the same ``"auto"`` choice between them) and its sign
convention, so ``components_``, ``explained_variance_`` and the projections
match scikit-learn's.
"""

from __future__ import annotations

import numbers

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_device, _check_X, _seed, _TransformerMixin

__all__ = ["PCA"]


class PCA(_TransformerMixin, _BaseEstimator):
    """Principal component analysis.

    Args:
        n_components: ``None`` (keep ``min(n_samples, n_features)``), an int,
            or a float in ``(0, 1)``: the fewest components explaining more than
            that fraction of the variance.
        whiten: scale projections to unit variance per component.
        svd_solver: ``"auto"`` (default; picks like scikit-learn), ``"full"``,
            ``"covariance_eigh"`` or ``"randomized"``.
        iterated_power: power iterations for ``"randomized"`` (``"auto"``: 7 or 4).
        n_oversamples: extra random directions for ``"randomized"`` (default 10).
        random_state: seed for ``"randomized"``; ``None`` draws from NumPy's RNG.
        device: ``"cpu"``, or ``"cuda"`` to fit on the GPU in float32 (needs
            ``kanok-gpu``). Only the randomized solver has a GPU version, so ``"auto"``
            means that one, and ``n_components`` must be an int or ``None``.
    """

    _fitted_attr = "components_"

    def __init__(
        self,
        n_components=None,
        *,
        whiten: bool = False,
        svd_solver: str = "auto",
        iterated_power="auto",
        n_oversamples: int = 10,
        random_state=None,
        device: str = "cpu",
    ):
        self.n_components = n_components
        self.whiten = whiten
        self.svd_solver = svd_solver
        self.iterated_power = iterated_power
        self.n_oversamples = n_oversamples
        self.random_state = random_state
        self.device = device

    def fit(self, X, y=None):
        """Finds the components.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: ignored, present for scikit-learn pipelines.

        Returns:
            The estimator itself, with ``components_``, ``explained_variance_``,
            ``explained_variance_ratio_``, ``singular_values_``, ``mean_``, ``noise_variance_``
            and ``n_components_`` set.
        """
        gpu = _check_device(self.device)
        X = _check_X(X)
        k = self.n_components
        count = ratio = None
        if isinstance(k, numbers.Integral) and not isinstance(k, bool):
            count = int(k)
        elif isinstance(k, numbers.Real) and 0.0 < k < 1.0:
            ratio = float(k)
        elif k is not None:
            raise ValueError(f"n_components must be None, an int or a float in (0, 1), got {k!r}")
        power = None if self.iterated_power == "auto" else int(self.iterated_power)
        solver = self.svd_solver
        if gpu:
            if solver not in ("auto", "randomized"):
                raise ValueError(f"device='cuda' has only the randomized solver, not {solver!r}")
            solver = "randomized"
        fitted = (gpu or _kanok).pca_fit(
            X,
            n_components=count,
            variance_ratio=ratio,
            svd_solver=solver,
            whiten=bool(self.whiten),
            iterated_power=power,
            n_oversamples=int(self.n_oversamples),
            random_state=_seed(self.random_state),
        )
        self.components_ = fitted["components"]
        self.explained_variance_ = fitted["explained_variance"]
        self.explained_variance_ratio_ = fitted["explained_variance_ratio"]
        self.singular_values_ = fitted["singular_values"]
        self.mean_ = fitted["mean"]
        self.noise_variance_ = fitted["noise_variance"]
        self.n_samples_ = fitted["n_samples"]
        self.n_components_ = self.components_.shape[0]
        self.n_features_in_ = X.shape[1]
        self._fit_svd_solver = fitted["solver"]
        self._n_features_out = self.n_components_
        return self

    def transform(self, X) -> np.ndarray:
        """Projections onto the components, shape ``(n_samples, n_components_)``."""
        self._check_is_fitted()
        X = _check_X(X, self.n_features_in_)
        Z = (X - self.mean_) @ self.components_.T
        if self.whiten:
            Z /= np.sqrt(self.explained_variance_)
        return Z

    def inverse_transform(self, X) -> np.ndarray:
        """Back to the original feature space (exact if all components are kept)."""
        self._check_is_fitted()
        Z = _check_X(X, self.n_components_)
        if self.whiten:
            return Z @ (np.sqrt(self.explained_variance_)[:, np.newaxis] * self.components_) + self.mean_
        return Z @ self.components_ + self.mean_
