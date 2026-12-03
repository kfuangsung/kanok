"""Tree ensembles with scikit-learn's API, built in Rust.

Gradient boosting follows scikit-learn's ``GradientBoostingRegressor`` /
``GradientBoostingClassifier`` step by step (same initial prediction, trees on
the negative gradient, Newton-step leaf values for log loss), so without
subsampling the fitted models match scikit-learn's to rounding.

Random forests follow scikit-learn's ``RandomForestClassifier`` /
``RandomForestRegressor``: each tree grows on a bootstrap sample (passed as
integer sample weights) and picks each split among ``max_features`` random
features; predictions average the trees. The random draws differ from
scikit-learn's, so the two agree statistically, not tree by tree. Trees are
grown in parallel on all CPU cores (limit with ``RAYON_NUM_THREADS``).
"""

from __future__ import annotations

import numbers

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_sample_weight, _check_X, _check_y, _r2_score
from kanok.tree import DecisionTreeClassifier, DecisionTreeRegressor, _tree_kwargs

__all__ = [
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
]


def _max_samples(value, bootstrap: bool, n_samples: int, sample_weight) -> int | None:
    """scikit-learn's ``max_samples``, resolved to a bootstrap sample size."""
    if value is None:
        return None
    if not bootstrap:
        raise ValueError("max_samples can only be set when bootstrap=True")
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        if value < 1:
            raise ValueError(f"max_samples must be >= 1, got {value}")
        return int(value)
    if isinstance(value, numbers.Real) and 0.0 < value <= 1.0:
        total = n_samples if sample_weight is None else float(np.sum(sample_weight))
        return max(int(value * total), 1)
    raise ValueError(f"max_samples must be None, an int >= 1 or a float in (0, 1], got {value!r}")


class _BaseForest(_BaseEstimator):
    _fitted_attr = "_forest"
    _tree_class: type

    def _forest_kwargs(self, X: np.ndarray, sample_weight) -> dict:
        if not (isinstance(self.n_estimators, numbers.Integral) and self.n_estimators >= 1):
            raise ValueError(f"n_estimators must be an int >= 1, got {self.n_estimators!r}")
        kwargs = _tree_kwargs(self, *X.shape)
        kwargs.update(
            n_estimators=int(self.n_estimators),
            bootstrap=bool(self.bootstrap),
            max_samples=_max_samples(self.max_samples, self.bootstrap, X.shape[0], sample_weight),
        )
        return kwargs

    def _set_forest(self, forest, X: np.ndarray) -> None:
        self._forest = forest
        self.n_features_in_ = X.shape[1]
        self.n_outputs_ = 1

    def _X(self, X) -> np.ndarray:
        self._check_is_fitted()
        return _check_X(X, self.n_features_in_, dtype=np.float32)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Mean of the trees' impurity-based importances, summing to 1."""
        self._check_is_fitted()
        return self._forest.feature_importances()

    @property
    def estimators_(self) -> list:
        """The fitted trees, as standalone decision-tree estimators (copies)."""
        self._check_is_fitted()
        trees = []
        for i in range(self._forest.n_estimators):
            tree = self._tree_class(**{k: getattr(self, k) for k in self._tree_class._param_names()})
            tree._set_tree(self._forest.tree(i), np.empty((0, self.n_features_in_)), {"max_features": None})
            if hasattr(self, "classes_"):
                tree.classes_, tree.n_classes_ = self.classes_, self.n_classes_
            trees.append(tree)
        return trees


class RandomForestClassifier(_BaseForest):
    """A random forest of classification trees; predicts by averaging probabilities.

    Args:
        n_estimators: number of trees (default 100).
        criterion: ``"gini"`` (default), ``"entropy"`` or ``"log_loss"``.
        max_features: features tried per split (default ``"sqrt"``).
        bootstrap: grow each tree on a bootstrap sample (default True).
        random_state: seed; ``None`` draws one from NumPy's global RNG.
        max_samples: bootstrap sample size: ``None`` (all rows), an int, or a fraction.

    The limits on each tree (``max_depth``, ``min_samples_split``, ``min_samples_leaf`` and
    ``min_impurity_decrease``) are those of :class:`kanok.DecisionTreeClassifier`.
    """

    _estimator_type = "classifier"
    _multiclass = True
    _tree_class = DecisionTreeClassifier

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        max_features: int | float | str | None = "sqrt",
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        random_state=None,
        max_samples: int | float | None = None,
    ):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.max_samples = max_samples

    def fit(self, X, y, sample_weight=None):
        """Grows the trees, in parallel.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: class labels, ``(n_samples,)``, of any type NumPy can sort.
            sample_weight: weight of each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``classes_``, ``estimators_`` and ``feature_importances_`` set.
        """
        X, y = _check_X(X, dtype=np.float32), _check_y(y)
        sample_weight = _check_sample_weight(sample_weight, X.shape[0])
        self.classes_, y_encoded = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        forest = _kanok.forest_classifier_fit(
            X,
            y_encoded.astype(np.uint32),
            sample_weight,
            criterion=self.criterion,
            **self._forest_kwargs(X, sample_weight),
        )
        self._set_forest(forest, X)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Mean class probabilities of the trees, shape ``(n_samples, n_classes)``."""
        X = self._X(X)
        return self._forest.predict(X)

    def predict_log_proba(self, X) -> np.ndarray:
        """Logarithm of ``predict_proba``."""
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def predict(self, X) -> np.ndarray:
        """The class with the highest mean probability for each sample."""
        proba = self.predict_proba(X)  # checks the model is fitted first
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X, y, sample_weight=None) -> float:
        """Mean accuracy."""
        return float(np.average(self.predict(X) == _check_y(y), weights=sample_weight))


class RandomForestRegressor(_BaseForest):
    """A random forest of regression trees; predicts the mean of the trees.

    Args:
        n_estimators: number of trees (default 100).
        criterion: ``"squared_error"`` (``"friedman_mse"`` accepted as an alias).
        max_features: features tried per split (default ``1.0``: all, as in scikit-learn).

    The other arguments are those of :class:`kanok.RandomForestClassifier`.
    """

    _estimator_type = "regressor"
    _tree_class = DecisionTreeRegressor

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        max_features: int | float | str | None = 1.0,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        random_state=None,
        max_samples: int | float | None = None,
    ):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.max_samples = max_samples

    def fit(self, X, y, sample_weight=None):
        """Grows the trees, in parallel.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: targets, ``(n_samples,)``.
            sample_weight: weight of each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``estimators_`` and ``feature_importances_`` set.
        """
        if self.criterion not in ("squared_error", "friedman_mse"):
            raise ValueError(f'criterion must be "squared_error", got {self.criterion!r}')
        X, y = _check_X(X, dtype=np.float32), _check_y(y).astype(np.float64)
        sample_weight = _check_sample_weight(sample_weight, X.shape[0])
        forest = _kanok.forest_regressor_fit(X, y, sample_weight, **self._forest_kwargs(X, sample_weight))
        self._set_forest(forest, X)
        return self

    def predict(self, X) -> np.ndarray:
        """Mean prediction of the trees, shape ``(n_samples,)``."""
        X = self._X(X)
        return self._forest.predict(X)[:, 0]

    def score(self, X, y, sample_weight=None) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X), sample_weight)


class _BaseGradientBoosting(_BaseEstimator):
    _fitted_attr = "_gb"

    def _boost_kwargs(self, X: np.ndarray) -> dict:
        if not (isinstance(self.n_estimators, numbers.Integral) and self.n_estimators >= 1):
            raise ValueError(f"n_estimators must be an int >= 1, got {self.n_estimators!r}")
        if not self.learning_rate >= 0:
            raise ValueError(f"learning_rate must be >= 0, got {self.learning_rate!r}")
        if not 0.0 < self.subsample <= 1.0:
            raise ValueError(f"subsample must be in (0, 1], got {self.subsample!r}")
        kwargs = _tree_kwargs(self, *X.shape)
        kwargs.update(
            n_estimators=int(self.n_estimators),
            learning_rate=float(self.learning_rate),
            subsample=float(self.subsample),
        )
        return kwargs

    def _set_model(self, gb, X: np.ndarray) -> None:
        self._gb = gb
        self.n_features_in_ = X.shape[1]
        self.n_estimators_ = gb.n_estimators
        self.train_score_ = gb.train_score

    def _X(self, X) -> np.ndarray:
        self._check_is_fitted()
        return _check_X(X, self.n_features_in_, dtype=np.float32)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Impurity-based importances averaged over the stage trees, summing to 1."""
        self._check_is_fitted()
        return self._gb.feature_importances()

    @property
    def estimators_(self) -> np.ndarray:
        """The fitted regression trees, shape ``(n_estimators_, n_trees_per_iteration_)`` (copies)."""
        self._check_is_fitted()
        k = getattr(self, "n_trees_per_iteration_", 1)
        out = np.empty((self.n_estimators_, k), dtype=object)
        for i in range(self.n_estimators_):
            for j in range(k):
                tree = DecisionTreeRegressor(max_depth=self.max_depth)
                tree._set_tree(self._gb.tree(i, j), np.empty((0, self.n_features_in_)), {"max_features": None})
                out[i, j] = tree
        return out


class GradientBoostingRegressor(_BaseGradientBoosting):
    """Gradient boosting for regression (squared error).

    Args:
        loss: ``"squared_error"`` (the only one so far).
        learning_rate: shrinks each tree's contribution (default 0.1).
        n_estimators: number of boosting stages (default 100).
        subsample: fraction of rows per stage; below 1 gives stochastic gradient boosting.
        max_depth: deepest allowed node of each tree (default 3).
        random_state: seed for ``subsample`` and ``max_features``.

    The other limits on each tree (``min_samples_split``, ``min_samples_leaf``,
    ``min_impurity_decrease`` and ``max_features``) are those of
    :class:`kanok.DecisionTreeRegressor`.
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        *,
        loss: str = "squared_error",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        random_state=None,
        max_features: int | float | str | None = None,
    ):
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state
        self.max_features = max_features

    def fit(self, X, y, sample_weight=None):
        """Fits one tree per stage.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: targets, ``(n_samples,)``.
            sample_weight: weight of each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``estimators_``, ``train_score_`` and ``feature_importances_`` set.
        """
        if self.loss != "squared_error":
            raise ValueError(f'loss must be "squared_error", got {self.loss!r}')
        X, y = _check_X(X, dtype=np.float32), _check_y(y).astype(np.float64)
        sample_weight = _check_sample_weight(sample_weight, X.shape[0])
        gb = _kanok.gb_regressor_fit(X, y, sample_weight, **self._boost_kwargs(X))
        self._set_model(gb, X)
        return self

    def predict(self, X) -> np.ndarray:
        """Predicted targets, shape ``(n_samples,)``."""
        X = self._X(X)
        return self._gb.predict(X)[:, 0]

    def score(self, X, y, sample_weight=None) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X), sample_weight)


class GradientBoostingClassifier(_BaseGradientBoosting):
    """Gradient boosting for classification (log loss), binary or multiclass.

    Two classes fit one tree per stage on the log-odds; ``K > 2`` classes fit
    ``K`` trees per stage, one per class score (softmax).

    Args:
        loss: ``"log_loss"`` (the only one so far).

    The other arguments are those of :class:`kanok.GradientBoostingRegressor`.
    """

    _estimator_type = "classifier"
    _multiclass = True

    def __init__(
        self,
        *,
        loss: str = "log_loss",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        random_state=None,
        max_features: int | float | str | None = None,
    ):
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state
        self.max_features = max_features

    def fit(self, X, y, sample_weight=None):
        """Fits one tree per stage, or one per class and stage.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: class labels, ``(n_samples,)``, of any type NumPy can sort.
            sample_weight: weight of each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``classes_``, ``estimators_``, ``train_score_`` and ``feature_importances_`` set.
        """
        if self.loss != "log_loss":
            raise ValueError(f'loss must be "log_loss", got {self.loss!r}')
        X, y = _check_X(X, dtype=np.float32), _check_y(y)
        sample_weight = _check_sample_weight(sample_weight, X.shape[0])
        self.classes_, y_encoded = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ < 2:
            raise ValueError(f"y needs at least 2 classes, got {self.n_classes_}")
        self.n_trees_per_iteration_ = 1 if self.n_classes_ == 2 else self.n_classes_
        gb = _kanok.gb_classifier_fit(X, y_encoded.astype(np.uint32), sample_weight, **self._boost_kwargs(X))
        self._set_model(gb, X)
        return self

    def decision_function(self, X) -> np.ndarray:
        """Log-odds of ``classes_[1]`` (two classes, shape ``(n,)``), or per-class scores ``(n, K)``."""
        X = self._X(X)
        raw = self._gb.decision_function(X)
        return raw[:, 0] if self.n_classes_ == 2 else raw

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities, shape ``(n_samples, n_classes)``."""
        X = self._X(X)
        return self._gb.predict(X)

    def predict_log_proba(self, X) -> np.ndarray:
        """Logarithm of ``predict_proba``."""
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def predict(self, X) -> np.ndarray:
        """The most likely class of each sample."""
        proba = self.predict_proba(X)  # checks the model is fitted first
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X, y, sample_weight=None) -> float:
        """Mean accuracy."""
        return float(np.average(self.predict(X) == _check_y(y), weights=sample_weight))
