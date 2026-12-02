"""Linear models with scikit-learn's API and objectives, fitted in Rust.

The classes follow scikit-learn's estimator conventions (``fit`` returns
``self``, fitted attributes end in ``_``, ``get_params``/``set_params``), so they
work with ``sklearn.base.clone``, pipelines and ``GridSearchCV`` without kanok
depending on scikit-learn.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np

from kanok import _kanok

__all__ = [
    "ConvergenceWarning",
    "Lasso",
    "LinearRegression",
    "LogisticRegression",
    "NotFittedError",
    "Ridge",
]


class ConvergenceWarning(UserWarning):
    """An iterative solver stopped at ``max_iter`` before reaching ``tol``."""


class NotFittedError(ValueError, AttributeError):
    """``predict`` (or similar) was called before ``fit``."""


def _check_X(X, n_features: int | None = None) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected a 2-D array (n_samples, n_features), got {X.ndim}-D")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(f"X has {X.shape[1]} features, but the model was fitted with {n_features}")
    return X


def _check_y(y) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D (one target per sample), got shape {y.shape}")
    return y


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R², with scikit-learn's convention for constant ``y_true``."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_res == 0.0:
        return 1.0
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


class _BaseEstimator:
    """``get_params``/``set_params``/``repr`` from the ``__init__`` signature."""

    _estimator_type: str | None = None

    @classmethod
    def _param_names(cls) -> list[str]:
        params = inspect.signature(cls.__init__).parameters.values()
        return sorted(p.name for p in params if p.name != "self")

    def get_params(self, deep: bool = True) -> dict:
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params):
        valid = self._param_names()
        for name, value in params.items():
            if name not in valid:
                raise ValueError(f"Invalid parameter {name!r} for {type(self).__name__}; valid: {valid}")
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        defaults = {
            p.name: p.default for p in inspect.signature(type(self).__init__).parameters.values() if p.name != "self"
        }
        changed = [f"{k}={v!r}" for k, v in self.get_params().items() if not _same(v, defaults.get(k))]
        return f"{type(self).__name__}({', '.join(changed)})"

    def __sklearn_tags__(self):
        """Estimator tags for scikit-learn >= 1.6 (only scikit-learn calls this)."""
        from sklearn.utils import ClassifierTags, RegressorTags, Tags, TargetTags

        kind = self._estimator_type
        return Tags(
            estimator_type=kind,
            target_tags=TargetTags(required=True),
            regressor_tags=RegressorTags() if kind == "regressor" else None,
            classifier_tags=ClassifierTags(multi_class=False) if kind == "classifier" else None,
        )

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "coef_"):
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet; call fit first.")

    def _warn_if_not_converged(self, converged: bool) -> None:
        if not converged:
            warnings.warn(
                f"{type(self).__name__} did not converge in max_iter={self.max_iter} iterations; "
                "increase max_iter or tol, or scale the features.",
                ConvergenceWarning,
                stacklevel=3,
            )


def _same(a, b) -> bool:
    try:
        return bool(a is b or a == b)
    except Exception:  # e.g. arrays
        return False


class _LinearRegressor(_BaseEstimator):
    _estimator_type = "regressor"

    def _set_fit(self, X: np.ndarray, coef, intercept: float, n_iter: int) -> None:
        self.coef_ = coef
        self.intercept_ = float(intercept)
        self.n_iter_ = int(n_iter)
        self.n_features_in_ = X.shape[1]

    def predict(self, X) -> np.ndarray:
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
        return self.classes_[(self.decision_function(X) > 0).astype(np.intp)]

    def score(self, X, y) -> float:
        """Mean accuracy."""
        return float(np.mean(self.predict(X) == _check_y(y)))
