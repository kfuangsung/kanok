"""XGBoost's histogram algorithm with its parameter names, built in Rust.

Follows the xgboost library's ``tree_method="hist"``: second-order gradients, regularized leaf
values and splits at the edges of quantile bins. Where a feature has at most ``max_bin`` distinct
values the trees are the same; with more, XGBoost's bins come from an approximate sketch and
kanok's from exact quantiles. Row and column sampling draw differently. All CPU cores are used
(limit with ``RAYON_NUM_THREADS``), and the model doesn't depend on their number.
"""

from __future__ import annotations

import numbers

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_sample_weight, _check_X, _check_y, _r2_score, _seed

__all__ = ["XGBClassifier", "XGBRegressor"]


class _BaseXGB(_BaseEstimator):
    _fitted_attr = "_model"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.3,
        max_bin: int = 256,
        reg_lambda: float = 1.0,
        reg_alpha: float = 0.0,
        gamma: float = 0.0,
        min_child_weight: float = 1.0,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        base_score: float | None = None,
        missing: float = np.nan,
        early_stopping_rounds: int | None = None,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_bin = max_bin
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.base_score = base_score
        self.missing = missing
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def _params(self) -> dict:
        params = {}
        for name, least in [("n_estimators", 1), ("max_depth", 1), ("max_bin", 2), ("early_stopping_rounds", 1)]:
            value = getattr(self, name)
            if not (name == "early_stopping_rounds" and value is None):
                if not (isinstance(value, numbers.Integral) and value >= least):
                    raise ValueError(f"{name} must be an int >= {least}, got {value!r}")
                value = int(value)
            params[name] = value
        for name in [
            "learning_rate",
            "reg_lambda",
            "reg_alpha",
            "gamma",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
        ]:
            params[name] = float(getattr(self, name))
        params["base_score"] = None if self.base_score is None else float(self.base_score)
        sampled = self.subsample < 1 or self.colsample_bytree < 1
        params["random_state"] = _seed(self.random_state) if sampled else 0
        return params

    def _features(self, X, n_features: int | None = None) -> np.ndarray:
        X = _check_X(X, n_features, dtype=np.float32)
        if self.missing is not None and not np.isnan(self.missing):
            X = np.where(X == np.float32(self.missing), np.float32(np.nan), X)
        return X

    def _fit(self, fit, X, y, sample_weight, eval_set, encode) -> None:
        X = self._features(X)
        sample_weight = _check_sample_weight(sample_weight, X.shape[0])
        if eval_set:
            Xv, yv = eval_set[-1]
            eval_set = self._features(Xv, X.shape[1]), encode(yv)
        else:
            eval_set = None
        model = fit(X, y, self._params(), sample_weight, eval_set)
        self._model = model
        self.n_features_in_ = X.shape[1]
        for name in ("best_iteration_", "evals_result_"):
            self.__dict__.pop(name, None)
        if eval_set is not None:
            self.evals_result_ = model.eval_loss
        if model.best_iteration is not None:
            self.best_iteration_ = model.best_iteration

    def _X(self, X) -> np.ndarray:
        self._check_is_fitted()
        return self._features(X, self.n_features_in_)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Mean gain of the splits on each feature, summing to 1."""
        self._check_is_fitted()
        return self._model.feature_importances()


class XGBRegressor(_BaseXGB):
    """XGBoost for regression (squared error).

    Args:
        n_estimators: number of boosting rounds (default 100).
        max_depth: deepest allowed leaf of each tree, 1 to 30 (default 6).
        learning_rate: shrinks each tree's contribution (default 0.3).
        max_bin: most bins per feature (default 256).
        reg_lambda: L2 penalty of the leaf values (default 1).
        reg_alpha: L1 penalty of the leaf values (default 0).
        gamma: smallest gain of a split (default 0).
        min_child_weight: smallest sum of second derivatives (for squared error, of weights) on either
            side of a split (default 1).
        subsample: fraction of rows per tree.
        colsample_bytree: fraction of features per tree.
        base_score: the prediction to start from; ``None`` for the mean of ``y``.
        missing: the value that means "missing" (default NaN). Each split learns which side those go to.
        early_stopping_rounds: stop after this many rounds without a better loss on ``eval_set``;
            predictions then use the rounds up to the best one.
        random_state: seed for ``subsample`` and ``colsample_bytree``.
    """

    _estimator_type = "regressor"

    def fit(self, X, y, sample_weight=None, eval_set=None):
        """Fits one tree per round.

        Args:
            X: samples, ``(n_samples, n_features)``; NaN (or ``missing``) where there is no value.
            y: targets, ``(n_samples,)``.
            sample_weight: weight of each sample; ``None`` for 1.
            eval_set: a list of ``(X, y)``; the loss on the last one is recorded after each round.

        Returns:
            The estimator itself, with ``n_features_in_`` set, ``evals_result_`` (the loss per round) with an
            ``eval_set``, and ``best_iteration_`` with early stopping.
        """

        def encode(y):
            return _check_y(y).astype(np.float64)

        self._fit(_kanok.xgb_regressor_fit, X, encode(y), sample_weight, eval_set, encode)
        return self

    def predict(self, X) -> np.ndarray:
        """Predicted targets, shape ``(n_samples,)``, as ``float32``."""
        X = self._X(X)
        return self._model.predict(X)[:, 0]

    def score(self, X, y, sample_weight=None) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X).astype(np.float64), sample_weight)


class XGBClassifier(_BaseXGB):
    """XGBoost for classification (log loss), binary or multiclass.

    Two classes fit one tree per round on the log-odds; ``K > 2`` classes fit ``K`` trees per round,
    one per class score (softmax).

    Args:
        n_estimators: number of boosting rounds (default 100).
        max_depth: deepest allowed leaf of each tree, 1 to 30 (default 6).
        learning_rate: shrinks each tree's contribution (default 0.3).
        base_score: the score to start from: for two classes, the probability of ``classes_[1]``.
            ``None`` for the class frequencies.

    The other arguments are those of :class:`kanok.XGBRegressor`.
    """

    _estimator_type = "classifier"
    _multiclass = True

    def fit(self, X, y, sample_weight=None, eval_set=None):
        """Fits one tree per round, or one per class and round.

        Args:
            X: samples, ``(n_samples, n_features)``; NaN (or ``missing``) where there is no value.
            y: class labels, ``(n_samples,)``, of any type NumPy can sort.
            sample_weight: weight of each sample; ``None`` for 1.
            eval_set: a list of ``(X, y)``; the loss on the last one is recorded after each round.

        Returns:
            The estimator itself, with ``classes_`` and ``n_features_in_`` set, ``evals_result_`` (the loss per
            round) with an ``eval_set``, and ``best_iteration_`` with early stopping.
        """
        classes, encoded = np.unique(_check_y(y), return_inverse=True)
        if len(classes) < 2:
            raise ValueError(f"y needs at least 2 classes, got {len(classes)}")

        def encode(y):
            y = _check_y(y)
            if not np.isin(y, classes).all():
                raise ValueError("eval_set has a class that y doesn't")
            return np.searchsorted(classes, y).astype(np.uint32)

        self._fit(_kanok.xgb_classifier_fit, X, encoded.astype(np.uint32), sample_weight, eval_set, encode)
        self.classes_ = classes
        self.n_classes_ = len(classes)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities, shape ``(n_samples, n_classes)``, as ``float32``."""
        X = self._X(X)
        return self._model.predict(X)

    def predict(self, X) -> np.ndarray:
        """The most likely class of each sample."""
        proba = self.predict_proba(X)  # checks the model is fitted first
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X, y, sample_weight=None) -> float:
        """Mean accuracy."""
        return float(np.average(self.predict(X) == _check_y(y), weights=sample_weight))
