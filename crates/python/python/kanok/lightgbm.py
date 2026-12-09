"""LightGBM's gradient boosting with its parameter names, built in Rust.

Follows the lightgbm library's CPU ``gbdt``: features cut into bins on a sample of the rows, trees
grown leaf by leaf (the leaf whose best split gains the most is split next) up to ``num_leaves``,
and ``min_child_samples`` rows in every leaf. The bins, the rows drawn by ``subsample`` and the
features drawn by ``colsample_bytree`` come from LightGBM's own random generator, so given the
same ``random_state`` both libraries grow the same trees. All CPU cores are used (limit with
``RAYON_NUM_THREADS``), and the model doesn't depend on their number.
"""

from __future__ import annotations

import numbers

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_sample_weight, _check_X, _check_y, _r2_score

__all__ = ["LGBMClassifier", "LGBMRegressor"]

_INT32 = np.iinfo(np.int32)


def _lgbm_seed(random_state) -> int | None:
    """LightGBM's ``seed``: ``None`` keeps its default seeds; a NumPy RNG is drawn from, as lightgbm does."""
    if random_state is None:
        return None
    if isinstance(random_state, (int, np.integer)):
        if not _INT32.min <= random_state <= _INT32.max:
            raise ValueError(f"random_state must fit in 32 bits, got {random_state}")
        return int(random_state)
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(_INT32.max))
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(_INT32.max))
    raise ValueError(f"random_state must be None, an int or a NumPy RNG, got {random_state!r}")


def _categorical(categorical_feature, n_features: int) -> list[int]:
    """Column indices of the categorical features; ``"auto"`` means none for an array."""
    if categorical_feature is None or (isinstance(categorical_feature, str) and categorical_feature == "auto"):
        return []
    indices = list(categorical_feature)
    for i in indices:
        if not isinstance(i, numbers.Integral) or isinstance(i, bool) or not 0 <= i < n_features:
            raise ValueError(f"categorical_feature must hold column indices below {n_features}, got {i!r}")
    return sorted({int(i) for i in indices})


class _BaseLGBM(_BaseEstimator):
    _fitted_attr = "_model"

    def __init__(
        self,
        *,
        boosting_type: str = "gbdt",
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample_for_bin: int = 200000,
        min_split_gain: float = 0.0,
        min_child_weight: float = 1e-3,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        random_state=None,
        importance_type: str = "split",
        max_bin: int = 255,
        early_stopping_round: int | None = None,
        max_cat_to_onehot: int = 4,
        max_cat_threshold: int = 32,
        cat_smooth: float = 10.0,
        cat_l2: float = 10.0,
        min_data_per_group: int = 100,
        data_sample_strategy: str = "bagging",
        top_rate: float = 0.2,
        other_rate: float = 0.1,
    ):
        self.boosting_type = boosting_type
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample_for_bin = subsample_for_bin
        self.min_split_gain = min_split_gain
        self.min_child_weight = min_child_weight
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.importance_type = importance_type
        self.max_bin = max_bin
        self.early_stopping_round = early_stopping_round
        self.max_cat_to_onehot = max_cat_to_onehot
        self.max_cat_threshold = max_cat_threshold
        self.cat_smooth = cat_smooth
        self.cat_l2 = cat_l2
        self.min_data_per_group = min_data_per_group
        self.data_sample_strategy = data_sample_strategy
        self.top_rate = top_rate
        self.other_rate = other_rate

    def _params(self) -> dict:
        if self.boosting_type not in ("gbdt", "goss"):
            raise ValueError(f"boosting_type must be 'gbdt' or 'goss', got {self.boosting_type!r}")
        if self.data_sample_strategy not in ("bagging", "goss"):
            raise ValueError(
                f"data_sample_strategy must be 'bagging' or 'goss', got {self.data_sample_strategy!r}"
            )
        if self.importance_type not in ("split", "gain"):
            raise ValueError(f"importance_type must be 'split' or 'gain', got {self.importance_type!r}")
        params = {}
        for name, least in [
            ("n_estimators", 1),
            ("num_leaves", 2),
            ("max_bin", 2),
            ("subsample_for_bin", 1),
            ("min_child_samples", 0),
            ("subsample_freq", 0),
            ("early_stopping_round", 1),
            ("max_cat_to_onehot", 1),
            ("max_cat_threshold", 1),
            ("min_data_per_group", 0),
        ]:
            value = getattr(self, name)
            if not (name == "early_stopping_round" and value is None):
                if not (isinstance(value, numbers.Integral) and value >= least):
                    raise ValueError(f"{name} must be an int >= {least}, got {value!r}")
                value = int(value)
            params[name] = value
        if not isinstance(self.max_depth, numbers.Integral):
            raise ValueError(f"max_depth must be an int, got {self.max_depth!r}")
        params["max_depth"] = int(self.max_depth) if self.max_depth > 0 else None
        for name in [
            "learning_rate",
            "min_split_gain",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "cat_smooth",
            "cat_l2",
            "top_rate",
            "other_rate",
        ]:
            params[name] = float(getattr(self, name))
        # As lightgbm reads boosting_type="goss": gbdt with GOSS.
        goss = self.boosting_type == "goss" or self.data_sample_strategy == "goss"
        params["data_sample_strategy"] = "goss" if goss else "bagging"
        params["random_state"] = _lgbm_seed(self.random_state)
        return params

    def _fit(self, fit, X, y, sample_weight, eval_set, categorical_feature, encode) -> None:
        X = _check_X(X, dtype=np.float32)
        sample_weight = _check_sample_weight(sample_weight, X.shape[0])
        params = self._params()
        params["categorical_feature"] = _categorical(categorical_feature, X.shape[1])
        if eval_set:
            Xv, yv = eval_set[-1]
            eval_set = _check_X(Xv, X.shape[1], dtype=np.float32), encode(yv)
        else:
            eval_set = None
        model = fit(X, y, params, sample_weight, eval_set)
        self._model = model
        self.n_features_in_ = X.shape[1]
        self.evals_result_ = {} if eval_set is None else {"valid_0": {self._metric: list(model.eval_loss)}}
        # Counted from 1, and 0 without early stopping, as in lightgbm.
        self.best_iteration_ = 0 if model.best_iteration is None else model.best_iteration + 1

    def _X(self, X) -> np.ndarray:
        self._check_is_fitted()
        return _check_X(X, self.n_features_in_, dtype=np.float32)

    @property
    def n_estimators_(self) -> int:
        """Boosting rounds actually done (fewer than ``n_estimators`` when no tree could split)."""
        self._check_is_fitted()
        return self._model.n_trees // self._columns

    @property
    def feature_importances_(self) -> np.ndarray:
        """Splits on each feature (``importance_type="split"``) or their total gain (``"gain"``)."""
        self._check_is_fitted()
        importances = self._model.feature_importances(self.importance_type)
        return importances.astype(np.int32) if self.importance_type == "split" else importances


class LGBMRegressor(_BaseLGBM):
    """LightGBM for regression (squared error).

    Args:
        boosting_type: ``"gbdt"``; ``"goss"`` is read as ``"gbdt"`` with
            ``data_sample_strategy="goss"``, as lightgbm reads it.
        num_leaves: most leaves of each tree (default 31).
        max_depth: deepest allowed leaf; ``-1`` (default) for no limit.
        learning_rate: shrinks each tree's contribution (default 0.1).
        n_estimators: number of boosting rounds (default 100).
        subsample_for_bin: rows sampled to find the bins (default 200,000).
        min_split_gain: smallest gain of a split (default 0).
        min_child_weight: smallest sum of second derivatives in a leaf (default 0.001).
        min_child_samples: fewest rows in a leaf (default 20).
        subsample: fraction of rows drawn every ``subsample_freq`` rounds.
        subsample_freq: rounds between draws of the rows; 0 (default) turns the drawing off.
        colsample_bytree: fraction of features per tree.
        reg_alpha: L1 penalty of the leaf values (default 0).
        reg_lambda: L2 penalty of the leaf values (default 0).
        random_state: LightGBM's ``seed``; ``None`` keeps LightGBM's default seeds.
        importance_type: what ``feature_importances_`` counts: ``"split"`` or ``"gain"``.
        max_bin: most bins per feature (default 255).
        early_stopping_round: stop after this many rounds without a better loss on ``eval_set``;
            predictions then use the rounds up to the best one.
        max_cat_to_onehot: a categorical feature with at most this many bins (one per category, plus
            one for missing and rare values) splits one category from the rest (default 4).
        max_cat_threshold: most categories sent left by one split (default 32).
        cat_smooth: added to a category's sum of second derivatives when the categories are ordered,
            and the fewest rows a category needs to be considered (default 10).
        cat_l2: L2 penalty added to ``reg_lambda`` for splits of several categories (default 10).
        min_data_per_group: fewest rows per group of categories added to a split (default 100).
        data_sample_strategy: ``"bagging"`` (default: all rows, or ``subsample`` of them) or ``"goss"``:
            gradient-based one-side sampling, which from round ``1 / learning_rate`` on keeps the
            ``top_rate`` share of rows with the largest ``|gradient × hessian|`` and draws an
            ``other_rate`` share of the others, their gradients scaled up to stand for the rest.
            The draws are those of lightgbm on one thread.
        top_rate: share of rows GOSS keeps for their gradients (default 0.2).
        other_rate: share of rows GOSS draws from the others (default 0.1).
    """

    _estimator_type = "regressor"
    _metric = "l2"
    _columns = 1

    def fit(self, X, y, sample_weight=None, eval_set=None, categorical_feature="auto"):
        """Fits one tree per round.

        Args:
            X: samples, ``(n_samples, n_features)``; NaN where there is no value.
            y: targets, ``(n_samples,)``.
            sample_weight: weight of each sample; ``None`` for 1.
            eval_set: a list of ``(X, y)``; the loss on the last one is recorded after each round.
            categorical_feature: indices of the columns that hold categories (whole numbers; negative
                values count as missing). ``"auto"`` (default): none.

        Returns:
            The estimator itself, with ``n_features_in_``, ``evals_result_`` (the loss per round, with an
            ``eval_set``) and ``best_iteration_`` (with early stopping) set.
        """

        def encode(y):
            return _check_y(y).astype(np.float64)

        self._fit(_kanok.lgbm_regressor_fit, X, encode(y), sample_weight, eval_set, categorical_feature, encode)
        return self

    def predict(self, X) -> np.ndarray:
        """Predicted targets, shape ``(n_samples,)``."""
        X = self._X(X)
        return self._model.predict(X)[:, 0]

    def score(self, X, y, sample_weight=None) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X), sample_weight)


class LGBMClassifier(_BaseLGBM):
    """LightGBM for classification (log loss), binary or multiclass.

    Two classes fit one tree per round on the log-odds; ``K > 2`` classes fit ``K`` trees per round,
    one per class score (softmax). The arguments are those of :class:`kanok.LGBMRegressor`.
    """

    _estimator_type = "classifier"
    _multiclass = True

    def fit(self, X, y, sample_weight=None, eval_set=None, categorical_feature="auto"):
        """Fits one tree per round, or one per class and round.

        Args:
            X: samples, ``(n_samples, n_features)``; NaN where there is no value.
            y: class labels, ``(n_samples,)``, of any type NumPy can sort.
            sample_weight: weight of each sample; ``None`` for 1.
            eval_set: a list of ``(X, y)``; the loss on the last one is recorded after each round.
            categorical_feature: indices of the columns that hold categories (whole numbers; negative
                values count as missing). ``"auto"`` (default): none.

        Returns:
            The estimator itself, with ``classes_``, ``n_features_in_``, ``evals_result_`` (the loss per
            round, with an ``eval_set``) and ``best_iteration_`` (with early stopping) set.
        """
        classes, encoded = np.unique(_check_y(y), return_inverse=True)
        if len(classes) < 2:
            raise ValueError(f"y needs at least 2 classes, got {len(classes)}")

        def encode(y):
            y = _check_y(y)
            if not np.isin(y, classes).all():
                raise ValueError("eval_set has a class that y doesn't")
            return np.searchsorted(classes, y).astype(np.uint32)

        self._metric = "binary_logloss" if len(classes) == 2 else "multi_logloss"
        self._columns = 1 if len(classes) == 2 else len(classes)
        self._fit(
            _kanok.lgbm_classifier_fit,
            X,
            encoded.astype(np.uint32),
            sample_weight,
            eval_set,
            categorical_feature,
            encode,
        )
        self.classes_ = classes
        self.n_classes_ = len(classes)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities, shape ``(n_samples, n_classes)``."""
        X = self._X(X)
        return self._model.predict(X)

    def predict(self, X) -> np.ndarray:
        """The most likely class of each sample."""
        proba = self.predict_proba(X)  # checks the model is fitted first
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X, y, sample_weight=None) -> float:
        """Mean accuracy."""
        return float(np.average(self.predict(X) == _check_y(y), weights=sample_weight))
