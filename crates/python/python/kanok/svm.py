"""Support vector machines with scikit-learn's API, solved in Rust.

``SVC`` and ``SVR`` solve the same problems as scikit-learn's (libsvm's C-SVC
and epsilon-SVR), with the same one-vs-one multiclass scheme and sign
conventions. They keep kernel values in ``float64`` where libsvm uses
``float32``, so iteration counts and the last digits differ.
"""

from __future__ import annotations

import numbers

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_sample_weight, _check_X, _check_y, _r2_score

__all__ = ["SVC", "SVR"]


class _BaseSVM(_BaseEstimator):
    _fitted_attr = "_model"

    def _solver_kwargs(self, X: np.ndarray) -> dict:
        gamma = self.gamma
        if isinstance(gamma, str):
            if gamma == "scale":
                var = X.var()
                gamma = 1.0 / (X.shape[1] * var) if var != 0 else 1.0
            elif gamma == "auto":
                gamma = 1.0 / X.shape[1]
            else:
                raise ValueError(f'gamma must be "scale", "auto" or a number >= 0, got {gamma!r}')
        if not (isinstance(self.degree, numbers.Integral) and self.degree >= 0):
            raise ValueError(f"degree must be an int >= 0, got {self.degree!r}")
        if not (isinstance(self.max_iter, numbers.Integral) and self.max_iter >= -1):
            raise ValueError(f"max_iter must be an int >= -1 (-1: no limit), got {self.max_iter!r}")
        self._gamma = float(gamma)
        return {
            "kernel": self.kernel,
            "degree": int(self.degree),
            "gamma": self._gamma,
            "coef0": float(self.coef0),
            "c": float(self.C),
            "tol": float(self.tol),
            "cache_size": float(self.cache_size),
            "shrinking": bool(self.shrinking),
            "max_iter": None if self.max_iter == -1 else int(self.max_iter),
        }

    def _X(self, X) -> np.ndarray:
        self._check_is_fitted()
        return _check_X(X, self.n_features_in_)

    @property
    def coef_(self) -> np.ndarray:
        """Feature weights, one row per decision function (linear kernel only)."""
        if self.kernel != "linear":
            raise AttributeError("coef_ is only available when using a linear kernel")
        self._check_is_fitted()
        return self._linear_coef()


class SVC(_BaseSVM):
    """C-support vector classification; more than two classes are handled one-vs-one.

    Args:
        C: penalty on margin violations, ``> 0`` (default 1).
        kernel: ``"rbf"`` (default), ``"linear"``, ``"poly"`` or ``"sigmoid"``.
        degree: of the polynomial kernel (default 3).
        gamma: kernel coefficient: ``"scale"`` (default, ``1/(n_features · X.var())``),
            ``"auto"`` (``1/n_features``) or a number.
        coef0: constant term of the polynomial and sigmoid kernels.
        shrinking: set aside samples unlikely to change while solving (default
            True); affects speed, not the solution.
        tol: stop when the optimality violation is below this (default 1e-3).
        cache_size: MiB for cached kernel rows (default 200).
        class_weight: ``None``, ``"balanced"`` or ``{label: weight}``, multiplying ``C``.
        max_iter: most solver steps per pair of classes; -1 (default) for no limit.
        decision_function_shape: ``"ovr"`` (default) or ``"ovo"``.
        break_ties: predict by ``decision_function`` rather than by votes.
    """

    _estimator_type = "classifier"
    _multiclass = True

    def __init__(
        self,
        *,
        C: float = 1.0,
        kernel: str = "rbf",
        degree: int = 3,
        gamma="scale",
        coef0: float = 0.0,
        shrinking: bool = True,
        tol: float = 1e-3,
        cache_size: float = 200,
        class_weight=None,
        max_iter: int = -1,
        decision_function_shape: str = "ovr",
        break_ties: bool = False,
    ):
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.shrinking = shrinking
        self.tol = tol
        self.cache_size = cache_size
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.decision_function_shape = decision_function_shape
        self.break_ties = break_ties

    def _class_weights(self, counts: np.ndarray) -> np.ndarray:
        k = len(self.classes_)
        if self.class_weight is None:
            return np.ones(k)
        if isinstance(self.class_weight, str):
            if self.class_weight != "balanced":
                raise ValueError(f'class_weight must be None, "balanced" or a dict, got {self.class_weight!r}')
            return counts.sum() / (k * counts)
        unknown = set(self.class_weight) - set(self.classes_.tolist())
        if unknown:
            raise ValueError(f"class_weight has labels that are not in y: {sorted(unknown, key=str)}")
        return np.array([float(self.class_weight.get(c, 1.0)) for c in self.classes_.tolist()])

    def fit(self, X, y, sample_weight=None):
        """Finds the support vectors.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: class labels, ``(n_samples,)``, of any type NumPy can sort.
            sample_weight: multiplies ``C`` for each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``classes_``, ``support_``, ``support_vectors_``,
            ``n_support_``, ``dual_coef_``, ``intercept_`` and ``n_iter_`` set.
        """
        if self.decision_function_shape not in ("ovr", "ovo"):
            raise ValueError(f'decision_function_shape must be "ovr" or "ovo", got {self.decision_function_shape!r}')
        X, y = _check_X(X), _check_y(y)
        classes, y_encoded, counts = np.unique(y, return_inverse=True, return_counts=True)
        if len(classes) < 2:
            raise ValueError(f"The number of classes has to be greater than one; got {len(classes)} class")
        self.classes_ = classes
        self.class_weight_ = self._class_weights(counts)
        weight = _check_sample_weight(sample_weight, X.shape[0])
        if self.class_weight is not None and len(y_encoded) == X.shape[0]:
            weight = self.class_weight_[y_encoded] * (1.0 if weight is None else weight)
        model = _kanok.svc_fit(X, y_encoded.astype(np.uint32), weight, **self._solver_kwargs(X))
        self._model = model
        # scikit-learn flips the signs for two classes, so that positive means classes_[1].
        sign = -1.0 if len(classes) == 2 else 1.0
        self.support_ = model.support
        self.support_vectors_ = model.support_vectors
        self.n_support_ = model.n_support
        self.dual_coef_ = sign * model.dual_coef
        self.intercept_ = sign * model.intercept
        self.n_iter_ = model.n_iter
        self.n_features_in_ = X.shape[1]
        self._warn_if_not_converged(model.converged)
        return self

    def _linear_coef(self) -> np.ndarray:
        if len(self.classes_) == 2:
            return self.dual_coef_ @ self.support_vectors_
        ends = np.cumsum(self.n_support_)
        groups = [slice(e - n, e) for e, n in zip(ends, self.n_support_)]
        k = len(groups)
        return np.array(
            [
                self.dual_coef_[b - 1, groups[a]] @ self.support_vectors_[groups[a]]
                + self.dual_coef_[a, groups[b]] @ self.support_vectors_[groups[b]]
                for a in range(k)
                for b in range(a + 1, k)
            ]
        )

    def decision_function(self, X) -> np.ndarray:
        """Two classes: ``(n,)``, positive for ``classes_[1]``. More: ``(n, n_classes)``
        for ``"ovr"``, or one column per pair of classes for ``"ovo"``."""
        X = self._X(X)
        if len(self.classes_) == 2:
            return -self._model.decision_ovo(X)[:, 0]
        if self.decision_function_shape == "ovr":
            return self._model.decision_ovr(X)
        return self._model.decision_ovo(X)

    def predict(self, X) -> np.ndarray:
        """The class of each sample, by one-vs-one votes (or see ``break_ties``)."""
        X = self._X(X)
        if self.break_ties and self.decision_function_shape == "ovo":
            raise ValueError("break_ties must be False when decision_function_shape is 'ovo'")
        if self.break_ties and len(self.classes_) > 2:
            return self.classes_[np.argmax(self.decision_function(X), axis=1)]
        return self.classes_[self._model.predict(X)]

    def score(self, X, y, sample_weight=None) -> float:
        """Mean accuracy."""
        return float(np.average(self.predict(X) == _check_y(y), weights=sample_weight))


class SVR(_BaseSVM):
    """Epsilon-support vector regression.

    Args:
        epsilon: errors up to this size cost nothing (default 0.1).
        C: penalty per unit of error beyond ``epsilon``, ``> 0`` (default 1).

    The other arguments are those of :class:`kanok.SVC`.
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        *,
        kernel: str = "rbf",
        degree: int = 3,
        gamma="scale",
        coef0: float = 0.0,
        tol: float = 1e-3,
        C: float = 1.0,
        epsilon: float = 0.1,
        shrinking: bool = True,
        cache_size: float = 200,
        max_iter: int = -1,
    ):
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.tol = tol
        self.C = C
        self.epsilon = epsilon
        self.shrinking = shrinking
        self.cache_size = cache_size
        self.max_iter = max_iter

    def fit(self, X, y, sample_weight=None):
        """Finds the support vectors.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: targets, ``(n_samples,)``.
            sample_weight: multiplies ``C`` for each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``support_``, ``support_vectors_``, ``n_support_``,
            ``dual_coef_``, ``intercept_`` and ``n_iter_`` set.
        """
        X, y = _check_X(X), _check_y(y).astype(np.float64)
        weight = _check_sample_weight(sample_weight, X.shape[0])
        model = _kanok.svr_fit(X, y, weight, epsilon=float(self.epsilon), **self._solver_kwargs(X))
        self._model = model
        self.support_ = model.support
        self.support_vectors_ = model.support_vectors
        self.n_support_ = np.array([len(self.support_)], dtype=np.int32)
        self.dual_coef_ = model.dual_coef[np.newaxis, :]
        self.intercept_ = np.array([model.intercept])
        self.n_iter_ = model.n_iter
        self.n_features_in_ = X.shape[1]
        self._warn_if_not_converged(model.converged)
        return self

    def _linear_coef(self) -> np.ndarray:
        return self.dual_coef_ @ self.support_vectors_

    def predict(self, X) -> np.ndarray:
        """Predicted targets, shape ``(n_samples,)``."""
        X = self._X(X)
        return self._model.predict(X)

    def score(self, X, y, sample_weight=None) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X), sample_weight)
