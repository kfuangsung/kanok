"""Decision trees (CART) with scikit-learn's API and algorithm, grown in Rust.

Same parameters, defaults and splitting rules as scikit-learn's
``DecisionTreeClassifier`` / ``DecisionTreeRegressor`` (``splitter="best"``):
on the same data they grow the same tree, apart from splits that tie exactly
(scikit-learn breaks those by visiting features in random order).
Features are cast to ``float32``, as in scikit-learn.
"""

from __future__ import annotations

import numbers

import numpy as np

from kanok import _kanok
from kanok._base import _BaseEstimator, _check_sample_weight, _check_X, _check_y, _r2_score, _seed

__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor"]


def _min_samples(value, n_samples: int, name: str, smallest: int) -> int:
    """An int count as is, or a float fraction of ``n_samples`` (rounded up)."""
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        if value < smallest:
            raise ValueError(f"{name} must be an int >= {smallest} or a float in (0, 1], got {value}")
        return int(value)
    if isinstance(value, numbers.Real) and 0.0 < value <= 1.0:
        return max(smallest, int(np.ceil(value * n_samples)))
    raise ValueError(f"{name} must be an int >= {smallest} or a float in (0, 1], got {value!r}")


def _max_features(value, n_features: int) -> int:
    """scikit-learn's ``max_features`` options, resolved to a count."""
    if value is None:
        return n_features
    if value == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if value == "log2":
        return max(1, int(np.log2(n_features)))
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        if not 1 <= value <= n_features:
            raise ValueError(f"max_features must be in [1, {n_features}], got {value}")
        return int(value)
    if isinstance(value, numbers.Real) and 0.0 < value <= 1.0:
        return max(1, int(value * n_features))
    raise ValueError(f"max_features must be None, 'sqrt', 'log2', an int or a float in (0, 1], got {value!r}")


def _check_max_depth(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= 1:
        return int(value)
    raise ValueError(f"max_depth must be None or an int >= 1, got {value!r}")


def _tree_kwargs(est, n_samples: int, n_features: int) -> dict:
    """The Rust fit arguments shared by every tree-based estimator."""
    if not est.min_impurity_decrease >= 0:
        raise ValueError(f"min_impurity_decrease must be >= 0, got {est.min_impurity_decrease}")
    max_features = _max_features(est.max_features, n_features)
    return {
        "max_depth": _check_max_depth(est.max_depth),
        "min_samples_split": _min_samples(est.min_samples_split, n_samples, "min_samples_split", 2),
        "min_samples_leaf": _min_samples(est.min_samples_leaf, n_samples, "min_samples_leaf", 1),
        "max_features": None if max_features == n_features else max_features,
        "min_impurity_decrease": float(est.min_impurity_decrease),
        "random_state": _seed(est.random_state),
    }


class TreeStructure:
    """A fitted tree's node arrays, named and shaped like scikit-learn's ``tree_``.

    Node ``i`` splits on ``feature[i]`` at ``threshold[i]`` (``x <= threshold``
    goes to ``children_left[i]``); leaves have children ``-1`` and feature
    ``-2``. ``value[i, 0]`` holds the node's mean target (regression) or class
    proportions (classification).
    """

    def __init__(self, tree):
        for name, array in tree.arrays().items():
            array.flags.writeable = False
            setattr(self, name, array)
        self.node_count = tree.node_count
        self.max_depth = tree.depth
        self.n_leaves = tree.n_leaves
        self.n_features = tree.n_features
        self.n_outputs = 1
        self.max_n_classes = tree.n_outputs

    def __repr__(self) -> str:
        return f"TreeStructure(node_count={self.node_count}, max_depth={self.max_depth})"


class _BaseDecisionTree(_BaseEstimator):
    _fitted_attr = "_tree"

    def _set_tree(self, tree, X: np.ndarray, kwargs: dict) -> None:
        self._tree = tree
        self.n_features_in_ = X.shape[1]
        self.n_outputs_ = 1
        self.max_features_ = kwargs["max_features"] or X.shape[1]

    def _X(self, X) -> np.ndarray:
        self._check_is_fitted()
        return _check_X(X, self.n_features_in_, dtype=np.float32)

    @property
    def tree_(self) -> TreeStructure:
        """The fitted tree's node arrays (:class:`kanok.tree.TreeStructure`)."""
        self._check_is_fitted()
        return TreeStructure(self._tree)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Impurity-based importances (mean decrease in impurity), summing to 1."""
        self._check_is_fitted()
        return self._tree.feature_importances()

    def get_depth(self) -> int:
        """Depth of the fitted tree; a single leaf has depth 0."""
        self._check_is_fitted()
        return self._tree.depth

    def get_n_leaves(self) -> int:
        """Number of leaves of the fitted tree."""
        self._check_is_fitted()
        return self._tree.n_leaves

    def apply(self, X) -> np.ndarray:
        """Index of the leaf each sample ends up in."""
        X = self._X(X)
        return self._tree.apply(X)


class DecisionTreeClassifier(_BaseDecisionTree):
    """A classification tree (CART).

    Args:
        criterion: ``"gini"`` (default), ``"entropy"`` or ``"log_loss"`` (same as entropy).
        max_depth: deepest allowed node; ``None`` grows until leaves are pure.
        min_samples_split: fewest samples (int, or fraction of the data) to split a node.
        min_samples_leaf: fewest samples (int, or fraction) each leaf keeps.
        max_features: features tried per split: ``None`` (all), ``"sqrt"``,
            ``"log2"``, an int or a fraction.
        random_state: seed for feature sampling (only used when ``max_features``
            is below the number of features).
        min_impurity_decrease: split only if the weighted impurity decrease is at least this.
    """

    _estimator_type = "classifier"
    _multiclass = True

    def __init__(
        self,
        *,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        max_features: int | float | str | None = None,
        random_state=None,
        min_impurity_decrease: float = 0.0,
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.min_impurity_decrease = min_impurity_decrease

    def fit(self, X, y, sample_weight=None):
        """Grows the tree.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: class labels, ``(n_samples,)``, of any type NumPy can sort.
            sample_weight: weight of each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``classes_``, ``tree_`` and ``feature_importances_`` set.
        """
        X, y = _check_X(X, dtype=np.float32), _check_y(y)
        self.classes_, y_encoded = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        kwargs = _tree_kwargs(self, *X.shape)
        tree = _kanok.tree_classifier_fit(
            X,
            y_encoded.astype(np.uint32),
            _check_sample_weight(sample_weight, X.shape[0]),
            criterion=self.criterion,
            **kwargs,
        )
        self._set_tree(tree, X, kwargs)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities, shape ``(n_samples, n_classes)``, columns in ``classes_`` order."""
        X = self._X(X)
        return self._tree.predict(X)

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


class DecisionTreeRegressor(_BaseDecisionTree):
    """A regression tree (CART) minimizing squared error.

    Args:
        criterion: ``"squared_error"`` (the only one so far; ``"friedman_mse"``
            is accepted as an alias, as scikit-learn 1.9 treats it).

    The other arguments are those of :class:`kanok.DecisionTreeClassifier`.
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        *,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        max_features: int | float | str | None = None,
        random_state=None,
        min_impurity_decrease: float = 0.0,
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.min_impurity_decrease = min_impurity_decrease

    def fit(self, X, y, sample_weight=None):
        """Grows the tree.

        Args:
            X: samples, ``(n_samples, n_features)``.
            y: targets, ``(n_samples,)``.
            sample_weight: weight of each sample; ``None`` for 1.

        Returns:
            The estimator itself, with ``tree_`` and ``feature_importances_`` set.
        """
        if self.criterion not in ("squared_error", "friedman_mse"):
            raise ValueError(f'criterion must be "squared_error", got {self.criterion!r}')
        X, y = _check_X(X, dtype=np.float32), _check_y(y).astype(np.float64)
        kwargs = _tree_kwargs(self, *X.shape)
        tree = _kanok.tree_regressor_fit(X, y, _check_sample_weight(sample_weight, X.shape[0]), **kwargs)
        self._set_tree(tree, X, kwargs)
        return self

    def predict(self, X) -> np.ndarray:
        """Predicted targets, shape ``(n_samples,)``."""
        X = self._X(X)
        return self._tree.predict(X)[:, 0]

    def score(self, X, y, sample_weight=None) -> float:
        """Coefficient of determination R²."""
        return _r2_score(_check_y(y).astype(np.float64), self.predict(X), sample_weight)
