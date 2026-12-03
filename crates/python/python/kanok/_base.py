"""Shared plumbing for the scikit-learn-style estimators."""

from __future__ import annotations

import inspect
import warnings

import numpy as np


class ConvergenceWarning(UserWarning):
    """An iterative solver stopped at ``max_iter`` before reaching ``tol``."""


class NotFittedError(ValueError, AttributeError):
    """``predict`` (or similar) was called before ``fit``."""


def _check_X(X, n_features: int | None = None, dtype=np.float64) -> np.ndarray:
    X = np.asarray(X, dtype=dtype)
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


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray, sample_weight=None) -> float:
    """R², with scikit-learn's convention for constant ``y_true``."""
    w = np.ones_like(y_true) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    ss_res = float(np.sum(w * (y_true - y_pred) ** 2))
    ss_tot = float(np.sum(w * (y_true - np.average(y_true, weights=w)) ** 2))
    if ss_res == 0.0:
        return 1.0
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


class _BaseEstimator:
    """``get_params``/``set_params``/``repr`` from the ``__init__`` signature."""

    _estimator_type: str | None = None
    _multiclass = False
    _requires_y = True
    _is_transformer = False

    @classmethod
    def _param_names(cls) -> list[str]:
        params = inspect.signature(cls.__init__).parameters.values()
        return sorted(p.name for p in params if p.name != "self")

    def get_params(self, deep: bool = True) -> dict:
        """The constructor arguments, as a dict (``deep`` is ignored, as no argument is an estimator)."""
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params):
        """Changes constructor arguments and returns the estimator; call ``fit`` again afterwards."""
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
        from sklearn.utils import ClassifierTags, RegressorTags, Tags, TargetTags, TransformerTags

        kind = self._estimator_type
        return Tags(
            estimator_type=kind,
            target_tags=TargetTags(required=self._requires_y),
            transformer_tags=TransformerTags() if self._is_transformer else None,
            regressor_tags=RegressorTags() if kind == "regressor" else None,
            classifier_tags=ClassifierTags(multi_class=self._multiclass) if kind == "classifier" else None,
        )

    _fitted_attr = "coef_"

    def _check_is_fitted(self) -> None:
        if not hasattr(self, self._fitted_attr):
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


def _check_sample_weight(sample_weight, n_samples: int) -> np.ndarray | None:
    if sample_weight is None:
        return None
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    if sample_weight.ndim == 0:
        return np.full(n_samples, float(sample_weight))
    if sample_weight.shape != (n_samples,):
        raise ValueError(f"sample_weight has shape {sample_weight.shape}, expected ({n_samples},)")
    return sample_weight


def _seed(random_state) -> int:
    """A 64-bit seed from ``random_state``, like scikit-learn's ``check_random_state``.

    ``None`` draws from NumPy's global RNG (so ``np.random.seed`` makes fits
    reproducible); an int is used as is; a ``RandomState``/``Generator`` is drawn from.
    """
    if random_state is None:
        return int(np.random.randint(np.iinfo(np.int32).max))
    if isinstance(random_state, (int, np.integer)):
        if random_state < 0:
            raise ValueError(f"random_state must be >= 0, got {random_state}")
        return int(random_state)
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(np.iinfo(np.int32).max))
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(np.iinfo(np.int64).max))
    raise ValueError(f"random_state must be None, an int or a NumPy RNG, got {random_state!r}")


class _TransformerMixin:
    """``fit_transform`` and ``get_feature_names_out`` for estimators with ``transform``."""

    _is_transformer = True

    def fit_transform(self, X, y=None, **fit_params):
        """Fits to ``X`` and returns ``transform(X)``."""
        return self.fit(X, y, **fit_params).transform(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """``<classname><i>`` for each output column, as scikit-learn names them."""
        self._check_is_fitted()
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}{i}" for i in range(self._n_features_out)], dtype=object)


def _check_device(device: str):
    """``None`` for the CPU, the ``kanok_gpu`` module for ``"cuda"``."""
    if device == "cpu":
        return None
    if device != "cuda":
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    try:
        import kanok_gpu
    except ImportError as e:
        raise ImportError("device='cuda' needs the GPU package: pip install kanok-gpu") from e
    return kanok_gpu
