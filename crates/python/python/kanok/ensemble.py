"""Tree ensembles with scikit-learn's API, built in Rust.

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

__all__ = ["RandomForestClassifier", "RandomForestRegressor"]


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
        max_depth, min_samples_split, min_samples_leaf, min_impurity_decrease:
            per-tree limits, as for :class:`kanok.DecisionTreeClassifier`.
        max_features: features tried per split (default ``"sqrt"``).
        bootstrap: grow each tree on a bootstrap sample (default True).
        random_state: seed; ``None`` draws one from NumPy's global RNG.
        max_samples: bootstrap sample size: ``None`` (all rows), an int, or a fraction.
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
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y, sample_weight=None) -> float:
        """Mean accuracy."""
        return float(np.average(self.predict(X) == _check_y(y), weights=sample_weight))


class RandomForestRegressor(_BaseForest):
    """A random forest of regression trees; predicts the mean of the trees.

    Args:
        n_estimators: number of trees (default 100).
        criterion: ``"squared_error"`` (``"friedman_mse"`` accepted as an alias).
        max_features: features tried per split (default ``1.0``: all, as in scikit-learn).
        Other arguments: as for :class:`RandomForestClassifier`.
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
        if self.criterion not in ("squared_error", "friedman_mse"):
            raise ValueError(f'criterion must be "squared_error", got {self.criterion!r}')
        X, y = _check_X(X, dtype=np.float32), _check_y(y).astype(np.float64)
        sample_weight = _check_sample_weight(sample_weight, X.shape[0])
        forest = _kanok.forest_regressor_fit(X, y, sample_weight, **self._forest_kwargs(X, sample_weight))
        self._set_forest(forest, X)
        return self

    def predict(self, X) -> np.ndarray:
        X = self._X(X)
        return self._forest.predict(X)[:, 0]

    def score(self, X, y, sample_weight=None) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X), sample_weight)
