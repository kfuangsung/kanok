"""Linear models with scikit-learn's API and objectives, fitted in Rust.

The classes follow scikit-learn's estimator conventions (``fit`` returns
``self``, fitted attributes end in ``_``, ``get_params``/``set_params``), so they
work with ``sklearn.base.clone``, pipelines and ``GridSearchCV`` without kanok
depending on scikit-learn.
"""

from __future__ import annotations

import numpy as np

from kanok import _kanok
from kanok._base import (
    ConvergenceWarning,
    NotFittedError,
    _BaseEstimator,
    _check_X,
    _check_y,
    _r2_score,
)

__all__ = [
    "ConvergenceWarning",
    "Lasso",
    "LinearRegression",
    "LogisticRegression",
    "NotFittedError",
    "Ridge",
]


class _LinearRegressor(_BaseEstimator):
    _estimator_type = "regressor"

    def _set_fit(self, X: np.ndarray, coef, intercept: float, n_iter: int) -> None:
        self.coef_ = coef
        self.intercept_ = float(intercept)
        self.n_iter_ = int(n_iter)
        self.n_features_in_ = X.shape[1]

    def predict(self, X) -> np.ndarray:
        """Predicted targets, shape ``(n_samples,)``."""
        self._check_is_fitted()
        return _check_X(X, self.n_features_in_) @ self.coef_ + self.intercept_

    def score(self, X, y) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X))


class LinearRegression(_LinearRegressor):
    """Ordinary least squares: minimizes ``‖y − Xw − b‖²``.

    Args:
        fit_intercept: fit ``b`` (default True).
        tol: for ``solver="lstsq"``, singular values below ``tol · σ_max`` count
            as zero, as in scikit-learn; for ``"gd"``, the gradient tolerance.
        solver: ``"lstsq"`` (SVD, exact; default) or ``"gd"`` (gradient descent).
        max_iter: gradient descent only.
    """

    def __init__(self, *, fit_intercept: bool = True, tol: float = 1e-6, solver: str = "lstsq", max_iter: int = 10_000):
        self.fit_intercept = fit_intercept
        self.tol = tol
        self.solver = solver
        self.max_iter = max_iter

    def fit(self, X, y):
        """Fits the coefficients.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: targets, ``(n_samples,)``.

        Returns:
            The estimator itself, with ``coef_``, ``intercept_`` and ``n_iter_`` set.
        """
        X, y = _check_X(X), _check_y(y)
        coef, intercept, n_iter, converged = _kanok.linear_regression_fit(
            X, y, self.fit_intercept, self.solver, self.max_iter, self.tol
        )
        self._set_fit(X, coef, intercept, n_iter)
        self._warn_if_not_converged(converged)
        return self


class Ridge(_LinearRegressor):
    """Ridge regression: minimizes ``‖y − Xw − b‖² + α‖w‖²`` (Cholesky).

    Args:
        alpha: regularization strength ``>= 0`` (default 1.0).
        fit_intercept: fit ``b`` (default True); ``b`` is not penalized.
    """

    def __init__(self, alpha: float = 1.0, *, fit_intercept: bool = True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        """Fits the coefficients.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: targets, ``(n_samples,)``.

        Returns:
            The estimator itself, with ``coef_`` and ``intercept_`` set.
        """
        X, y = _check_X(X), _check_y(y)
        coef, intercept, n_iter, _ = _kanok.ridge_fit(X, y, self.alpha, self.fit_intercept)
        self._set_fit(X, coef, intercept, n_iter)
        return self


class Lasso(_LinearRegressor):
    """Lasso: minimizes ``(1/2n)‖y − Xw − b‖² + α‖w‖₁`` by coordinate descent.

    Args:
        alpha: L1 strength ``>= 0`` (default 1.0); larger gives sparser ``coef_``.
        fit_intercept: fit ``b`` (default True); ``b`` is not penalized.
        max_iter: most sweeps over the features (default 1000).
        tol: duality-gap tolerance relative to ``‖y‖²`` (default 1e-4).
    """

    def __init__(self, alpha: float = 1.0, *, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-4):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        """Fits the coefficients.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: targets, ``(n_samples,)``.

        Returns:
            The estimator itself, with ``coef_``, ``intercept_`` and ``n_iter_`` set.
        """
        X, y = _check_X(X), _check_y(y)
        coef, intercept, n_iter, converged = _kanok.lasso_fit(
            X, y, self.alpha, self.fit_intercept, self.max_iter, self.tol
        )
        self._set_fit(X, coef, intercept, n_iter)
        self._warn_if_not_converged(converged)
        return self


class LogisticRegression(_BaseEstimator):
    """Binary logistic regression: minimizes ``C·Σ logloss + ½‖w‖²``.

    Labels can be any two values (``classes_`` holds them sorted; the second is
    the positive class). More than two classes is not supported yet.

    Args:
        C: inverse regularization strength ``> 0`` (default 1.0).
        fit_intercept: fit ``b`` (default True); ``b`` is not penalized.
        solver: ``"newton"`` (default) or ``"gd"`` (gradient descent).
        max_iter: most iterations (default 100).
        tol: gradient tolerance on the mean log-loss objective (default 1e-4).
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        C: float = 1.0,
        *,
        fit_intercept: bool = True,
        solver: str = "newton",
        max_iter: int = 100,
        tol: float = 1e-4,
    ):
        self.C = C
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        """Fits the coefficients.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: class labels, ``(n_samples,)``: exactly two different values.

        Returns:
            The estimator itself, with ``classes_``, ``coef_``, ``intercept_`` and ``n_iter_`` set.
        """
        X, y = _check_X(X), _check_y(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(f"LogisticRegression supports exactly 2 classes for now, got {len(classes)}")
        y01 = (y == classes[1]).astype(np.float64)
        coef, intercept, n_iter, converged = _kanok.logistic_regression_fit(
            X, y01, self.C, self.fit_intercept, self.solver, self.max_iter, self.tol
        )
        self.classes_ = classes
        self.coef_ = coef[np.newaxis, :]
        self.intercept_ = np.array([intercept])
        self.n_iter_ = np.array([n_iter])
        self.n_features_in_ = X.shape[1]
        self._warn_if_not_converged(converged)
        return self

    def decision_function(self, X) -> np.ndarray:
        """Log-odds of ``classes_[1]``."""
        self._check_is_fitted()
        return _check_X(X, self.n_features_in_) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X) -> np.ndarray:
        """Probabilities, shape ``(n_samples, 2)``, columns in ``classes_`` order."""
        z = self.decision_function(X)
        p = np.exp(-np.logaddexp(0.0, -z))  # sigmoid, without overflow
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        """The more likely class of each sample."""
        return self.classes_[(self.decision_function(X) > 0).astype(np.intp)]

    def score(self, X, y) -> float:
        """Mean accuracy."""
        return float(np.mean(self.predict(X) == _check_y(y)))
