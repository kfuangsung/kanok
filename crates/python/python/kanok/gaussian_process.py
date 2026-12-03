"""Gaussian process regression with scikit-learn's API, computed in Rust.

The kernel has a fixed form, ``variance * (RBF or Matern) + noise``, which is
scikit-learn's ``ConstantKernel * RBF + WhiteKernel`` (or ``Matern``). Given the
same hyperparameters the results agree; fitting uses a different optimizer, so
it can end in a different local maximum of the likelihood.
"""

from __future__ import annotations

import numbers

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_X, _check_y, _r2_score, _seed

__all__ = ["GaussianProcessRegressor"]


def _bounds(value, name: str) -> tuple[float, float] | None:
    if isinstance(value, str):
        if value != "fixed":
            raise ValueError(f'{name} must be "fixed" or (low, high), got {value!r}')
        return None
    try:
        low, high = value
        return float(low), float(high)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be "fixed" or (low, high), got {value!r}') from None


class GaussianProcessRegressor(_BaseEstimator):
    """Gaussian process regression.

    Args:
        kernel: ``"rbf"`` (default), ``"matern12"``, ``"matern32"`` or ``"matern52"``
            (scikit-learn's ``Matern`` with ``nu`` 0.5, 1.5 and 2.5).
        ard: fit one length scale per feature (default False).
        variance: starting kernel variance (default 1).
        length_scale: starting length scale (default 1), or one per feature.
        noise: starting noise variance (default 0, which stays 0).
        variance_bounds, length_scale_bounds, noise_bounds: where to look for
            each hyperparameter, ``(low, high)`` or ``"fixed"``.
        alpha: added to the diagonal for numerical stability (default 1e-10); not
            part of predicted variances.
        optimizer: ``"bfgs"`` (default) maximizes the marginal likelihood;
            ``None`` keeps the starting hyperparameters.
        n_restarts_optimizer: extra runs from random starting points (default 0).
        normalize_y: fit to ``y`` scaled to mean 0, variance 1; hyperparameters
            are then on that scale.
        random_state: for the restarts.
    """

    _estimator_type = "regressor"
    _fitted_attr = "_model"

    def __init__(
        self,
        kernel: str = "rbf",
        *,
        ard: bool = False,
        variance: float = 1.0,
        length_scale=1.0,
        noise: float = 0.0,
        variance_bounds=(1e-5, 1e5),
        length_scale_bounds=(1e-5, 1e5),
        noise_bounds=(1e-5, 1e5),
        alpha: float = 1e-10,
        optimizer: str | None = "bfgs",
        n_restarts_optimizer: int = 0,
        normalize_y: bool = False,
        random_state=None,
    ):
        self.kernel = kernel
        self.ard = ard
        self.variance = variance
        self.length_scale = length_scale
        self.noise = noise
        self.variance_bounds = variance_bounds
        self.length_scale_bounds = length_scale_bounds
        self.noise_bounds = noise_bounds
        self.alpha = alpha
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.normalize_y = normalize_y
        self.random_state = random_state

    def fit(self, X, y):
        """Fits the hyperparameters (unless ``optimizer=None``) and the model.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: targets, ``(n_samples,)``.

        Returns:
            The estimator itself, with ``variance_``, ``length_scale_``, ``noise_``,
            ``theta_`` (their free logarithms), ``log_marginal_likelihood_value_``, ``n_iter_``,
            ``X_train_``, ``alpha_`` and ``L_`` set.
        """
        if self.optimizer not in ("bfgs", None):
            raise ValueError(f'optimizer must be "bfgs" or None, got {self.optimizer!r}')
        if not (isinstance(self.n_restarts_optimizer, numbers.Integral) and self.n_restarts_optimizer >= 0):
            raise ValueError(f"n_restarts_optimizer must be an int >= 0, got {self.n_restarts_optimizer!r}")
        X, y = _check_X(X), _check_y(y).astype(np.float64)
        model = _kanok.gpr_fit(
            X,
            y,
            kernel=self.kernel,
            ard=bool(self.ard),
            variance=float(self.variance),
            length_scale=np.atleast_1d(np.asarray(self.length_scale, dtype=np.float64)).tolist(),
            noise=float(self.noise),
            variance_bounds=_bounds(self.variance_bounds, "variance_bounds"),
            length_scale_bounds=_bounds(self.length_scale_bounds, "length_scale_bounds"),
            noise_bounds=_bounds(self.noise_bounds, "noise_bounds"),
            alpha=float(self.alpha),
            optimize=self.optimizer is not None,
            n_restarts=int(self.n_restarts_optimizer),
            normalize_y=bool(self.normalize_y),
            random_state=_seed(self.random_state),
        )
        self._model = model
        self.X_train_ = X.copy()
        self.variance_ = model.variance
        length_scale = model.length_scale
        self.length_scale_ = length_scale if self.ard or len(length_scale) > 1 else float(length_scale[0])
        self.noise_ = model.noise
        self.theta_ = model.theta
        self.alpha_ = model.dual_coef
        self.L_ = model.cholesky
        self.log_marginal_likelihood_value_ = model.log_marginal_likelihood
        self.n_iter_ = model.n_iter
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X, return_std: bool = False, return_cov: bool = False, include_noise: bool = True):
        """Predictive mean, and optionally the standard deviations or covariance.

        These describe new noisy observations, like scikit-learn's; pass
        ``include_noise=False`` for the underlying function.
        """
        if return_std and return_cov:
            raise ValueError("At most one of return_std or return_cov can be requested.")
        self._check_is_fitted()
        X = _check_X(X, self.n_features_in_)
        if return_std:
            return self._model.predict_std(X, include_noise)
        if return_cov:
            return self._model.predict_cov(X, include_noise)
        return self._model.predict(X)

    def log_marginal_likelihood(self, theta=None, eval_gradient: bool = False):
        """Log marginal likelihood of the training data at ``theta`` (default: the
        fitted ``theta_``): logs of the free hyperparameters, in the order
        variance, length scale(s), noise."""
        self._check_is_fitted()
        if theta is None:
            if eval_gradient:
                raise ValueError("Gradient can only be evaluated for theta!=None")
            return self.log_marginal_likelihood_value_
        value, gradient = self._model.log_marginal_likelihood_at(theta)
        return (value, gradient) if eval_gradient else value

    def score(self, X, y, sample_weight=None) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X), sample_weight)
