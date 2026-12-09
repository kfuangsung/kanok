from typing import Any, Sequence, overload

import numpy as np
import numpy.typing as npt

__version__: str

class BM25:
    """Okapi BM25 with Lucene's IDF over pre-tokenized documents."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None: ...
    def get_scores(self, query: Sequence[str]) -> npt.NDArray[np.float64]: ...
    def get_batch_scores(self, queries: Sequence[Sequence[str]]) -> npt.NDArray[np.float64]: ...
    @overload
    def top_k(self, query: Sequence[str], k: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]: ...
    @overload
    def top_k(
        self, query: Sequence[Sequence[str]], k: int
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]: ...
    def __len__(self) -> int: ...

class CosineIndex:
    """Exact top-k cosine similarity search (brute force, parallel)."""

    def __init__(self, embeddings: npt.ArrayLike) -> None: ...
    def add(self, embeddings: npt.ArrayLike) -> None: ...
    def search(self, queries: npt.ArrayLike, k: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...
    @property
    def dim(self) -> int: ...
    def __len__(self) -> int: ...

class HNSW:
    """HNSW approximate nearest-neighbor search (cosine or Euclidean)."""

    def __init__(self, dim: int, m: int = 16, ef_construction: int = 200, seed: int = 42, metric: str = "cosine") -> None: ...
    def add(self, embeddings: npt.ArrayLike, parallel: bool = False) -> None: ...
    def search(
        self, queries: npt.ArrayLike, k: int, ef: int = 50
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]: ...
    @property
    def dim(self) -> int: ...
    def __len__(self) -> int: ...

# Linear models: fit functions behind kanok.linear_model. Each returns
# (coef, intercept, n_iter, converged).
def linear_regression_fit(
    x: npt.ArrayLike, y: npt.ArrayLike, fit_intercept: bool = True, solver: str = "lstsq", max_iter: int = 10_000, tol: float = 1e-6
) -> tuple[npt.NDArray[np.float64], float, int, bool]: ...
def ridge_fit(
    x: npt.ArrayLike, y: npt.ArrayLike, alpha: float = 1.0, fit_intercept: bool = True
) -> tuple[npt.NDArray[np.float64], float, int, bool]: ...
def lasso_fit(
    x: npt.ArrayLike, y: npt.ArrayLike, alpha: float = 1.0, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-4
) -> tuple[npt.NDArray[np.float64], float, int, bool]: ...
def logistic_regression_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    c: float = 1.0,
    fit_intercept: bool = True,
    solver: str = "newton",
    max_iter: int = 100,
    tol: float = 1e-4,
) -> tuple[npt.NDArray[np.float64], float, int, bool]: ...

# Decision trees: fit functions behind kanok.tree, returning a fitted Tree.
class Tree:
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def apply(self, x: npt.ArrayLike) -> npt.NDArray[np.int64]: ...
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    def arrays(self) -> dict[str, npt.NDArray[Any]]: ...
    @property
    def node_count(self) -> int: ...
    @property
    def depth(self) -> int: ...
    @property
    def n_leaves(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    @property
    def n_outputs(self) -> int: ...

def tree_regressor_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    sample_weight: npt.ArrayLike | None = None,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: int | None = None,
    min_impurity_decrease: float = 0.0,
    random_state: int = 0,
) -> Tree: ...
def tree_classifier_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    sample_weight: npt.ArrayLike | None = None,
    criterion: str = "gini",
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: int | None = None,
    min_impurity_decrease: float = 0.0,
    random_state: int = 0,
) -> Tree: ...

# Random forests: fit functions behind kanok.ensemble.
class Forest:
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    def tree(self, i: int) -> Tree: ...
    @property
    def n_estimators(self) -> int: ...

def forest_regressor_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    sample_weight: npt.ArrayLike | None = None,
    n_estimators: int = 100,
    bootstrap: bool = True,
    max_samples: int | None = None,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: int | None = None,
    min_impurity_decrease: float = 0.0,
    random_state: int = 0,
) -> Forest: ...
def forest_classifier_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    sample_weight: npt.ArrayLike | None = None,
    criterion: str = "gini",
    n_estimators: int = 100,
    bootstrap: bool = True,
    max_samples: int | None = None,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: int | None = None,
    min_impurity_decrease: float = 0.0,
    random_state: int = 0,
) -> Forest: ...

# Gradient boosting: fit functions behind kanok.ensemble.
class GradientBoosting:
    def decision_function(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    def tree(self, i: int, k: int) -> Tree: ...
    @property
    def train_score(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_estimators(self) -> int: ...

def gb_regressor_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    sample_weight: npt.ArrayLike | None = None,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    subsample: float = 1.0,
    max_depth: int | None = 3,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: int | None = None,
    min_impurity_decrease: float = 0.0,
    random_state: int = 0,
) -> GradientBoosting: ...
def gb_classifier_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    sample_weight: npt.ArrayLike | None = None,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    subsample: float = 1.0,
    max_depth: int | None = 3,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: int | None = None,
    min_impurity_decrease: float = 0.0,
    random_state: int = 0,
) -> GradientBoosting: ...

# XGBoost: fit functions behind kanok.xgboost.
class XgbModel:
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.float32]: ...
    def margin(self, x: npt.ArrayLike) -> npt.NDArray[np.float32]: ...
    def feature_importances(self) -> npt.NDArray[np.float32]: ...
    def tree(self, t: int) -> dict[str, Any]: ...
    @property
    def eval_loss(self) -> npt.NDArray[np.float64]: ...
    @property
    def best_iteration(self) -> int | None: ...
    @property
    def n_trees(self) -> int: ...

def xgb_regressor_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    params: dict[str, Any],
    sample_weight: npt.ArrayLike | None = None,
    eval: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
) -> XgbModel: ...
def xgb_classifier_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    params: dict[str, Any],
    sample_weight: npt.ArrayLike | None = None,
    eval: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
) -> XgbModel: ...

# LightGBM: fit functions behind kanok.lightgbm.
class LgbmModel:
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def margin(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def feature_importances(self, kind: str) -> npt.NDArray[np.float64]: ...
    def tree(self, t: int) -> dict[str, Any]: ...
    @property
    def eval_loss(self) -> npt.NDArray[np.float64]: ...
    @property
    def best_iteration(self) -> int | None: ...
    @property
    def n_trees(self) -> int: ...

def lgbm_regressor_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    params: dict[str, Any],
    sample_weight: npt.ArrayLike | None = None,
    eval: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
) -> LgbmModel: ...
def lgbm_classifier_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    params: dict[str, Any],
    sample_weight: npt.ArrayLike | None = None,
    eval: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
) -> LgbmModel: ...

# K-means: fit function behind kanok.cluster.
class KMeansModel:
    def __init__(
        self,
        centers: npt.NDArray[np.float64],
        labels: npt.NDArray[np.int32],
        inertia: float,
        n_iter: int,
    ) -> None: ...
    @property
    def centers(self) -> npt.NDArray[np.float64]: ...
    @property
    def labels(self) -> npt.NDArray[np.int32]: ...
    @property
    def inertia(self) -> float: ...
    @property
    def n_iter(self) -> int: ...
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.int32]: ...
    def transform(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def score(self, x: npt.ArrayLike, sample_weight: npt.ArrayLike | None = None) -> float: ...

def kmeans_fit(
    x: npt.ArrayLike,
    n_clusters: int = 8,
    init: str | npt.ArrayLike | None = None,
    n_init: int | None = None,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int = 0,
    sample_weight: npt.ArrayLike | None = None,
) -> KMeansModel: ...

# PCA: fit function behind kanok.decomposition (returns the fitted arrays).
def pca_fit(
    x: npt.ArrayLike,
    n_components: int | None = None,
    variance_ratio: float | None = None,
    svd_solver: str = "auto",
    whiten: bool = False,
    iterated_power: int | None = None,
    n_oversamples: int = 10,
    random_state: int = 0,
) -> dict[str, Any]: ...

# t-SNE and UMAP: functions behind kanok.manifold.
def tsne_fit(
    x: npt.ArrayLike,
    n_components: int = 2,
    perplexity: float = 30.0,
    early_exaggeration: float = 12.0,
    learning_rate: float | None = None,
    max_iter: int = 1000,
    n_iter_without_progress: int = 300,
    min_grad_norm: float = 1e-7,
    metric: str = "euclidean",
    init: str = "pca",
    init_array: npt.ArrayLike | None = None,
    method: str = "barnes_hut",
    angle: float = 0.5,
    random_state: int = 0,
) -> dict[str, Any]: ...
def tsne_objective(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    perplexity: float = 30.0,
    metric: str = "euclidean",
    method: str = "barnes_hut",
    angle: float = 0.5,
) -> tuple[float, npt.NDArray[np.float64]]: ...

class UmapModel:
    embedding: npt.NDArray[np.float32]
    sigmas: npt.NDArray[np.float64]
    rhos: npt.NDArray[np.float64]
    ab: tuple[float, float]
    n_neighbors: int
    def graph(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32], npt.NDArray[np.int64]]: ...
    def transform(self, x: npt.ArrayLike) -> npt.NDArray[np.float32]: ...

def umap_fit(
    x: npt.ArrayLike,
    n_neighbors: int = 15,
    n_components: int = 2,
    metric: str = "euclidean",
    n_epochs: int | None = None,
    learning_rate: float = 1.0,
    init: str = "spectral",
    init_array: npt.ArrayLike | None = None,
    min_dist: float = 0.1,
    spread: float = 1.0,
    negative_sample_rate: int = 5,
    random_state: int = 0,
    reproducible: bool = True,
    transform_seed: int = 42,
    neighbors: npt.NDArray[np.uint32] | None = None,
) -> UmapModel: ...

# Random projections: fit function behind kanok.random_projection.
class RandomProjection:
    def transform(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def dense(self) -> npt.NDArray[np.float64]: ...
    def csr(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64], tuple[int, int]]: ...
    @property
    def n_components(self) -> int: ...
    @property
    def density(self) -> float: ...

def random_projection_fit(
    x: npt.ArrayLike,
    sparse: bool,
    n_components: int | None = None,
    eps: float = 0.1,
    density: float | None = None,
    random_state: int = 0,
) -> RandomProjection: ...

# Support vector machines: fit functions behind kanok.svm.
class SvcModel:
    @property
    def support(self) -> npt.NDArray[np.int32]: ...
    @property
    def support_vectors(self) -> npt.NDArray[np.float64]: ...
    @property
    def dual_coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_support(self) -> npt.NDArray[np.int32]: ...
    @property
    def n_iter(self) -> npt.NDArray[np.int32]: ...
    @property
    def converged(self) -> bool: ...
    def decision_ovo(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def decision_ovr(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.int32]: ...

def svc_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    sample_weight: npt.ArrayLike | None = None,
    c: float = 1.0,
    kernel: str = "rbf",
    degree: int = 3,
    gamma: float = 1.0,
    coef0: float = 0.0,
    tol: float = 1e-3,
    cache_size: float = 200.0,
    max_iter: int | None = None,
    shrinking: bool = True,
) -> SvcModel: ...

class SvrModel:
    @property
    def support(self) -> npt.NDArray[np.int32]: ...
    @property
    def support_vectors(self) -> npt.NDArray[np.float64]: ...
    @property
    def dual_coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def n_iter(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...

def svr_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    sample_weight: npt.ArrayLike | None = None,
    epsilon: float = 0.1,
    c: float = 1.0,
    kernel: str = "rbf",
    degree: int = 3,
    gamma: float = 1.0,
    coef0: float = 0.0,
    tol: float = 1e-3,
    cache_size: float = 200.0,
    max_iter: int | None = None,
    shrinking: bool = True,
) -> SvrModel: ...

class GprModel:
    @property
    def variance(self) -> float: ...
    @property
    def length_scale(self) -> npt.NDArray[np.float64]: ...
    @property
    def noise(self) -> float: ...
    @property
    def theta(self) -> npt.NDArray[np.float64]: ...
    @property
    def dual_coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def cholesky(self) -> npt.NDArray[np.float64]: ...
    @property
    def log_marginal_likelihood(self) -> float: ...
    @property
    def n_iter(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    def log_marginal_likelihood_at(self, theta: npt.ArrayLike) -> tuple[float, npt.NDArray[np.float64]]: ...
    def predict(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    def predict_std(
        self, x: npt.ArrayLike, include_noise: bool
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def predict_cov(
        self, x: npt.ArrayLike, include_noise: bool
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...

def gpr_fit(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    kernel: str,
    ard: bool,
    variance: float,
    length_scale: list[float],
    noise: float,
    variance_bounds: tuple[float, float] | None,
    length_scale_bounds: tuple[float, float] | None,
    noise_bounds: tuple[float, float] | None,
    alpha: float,
    optimize: bool,
    n_restarts: int,
    normalize_y: bool,
    random_state: int,
) -> GprModel: ...

class BayesOpt:
    def __init__(
        self,
        space: list[tuple[float, float, bool]],
        *,
        n_initial_points: int,
        acq_func: str,
        xi: float,
        kappa: float,
        noise: float | None,
        random_state: int,
    ) -> None: ...
    def ask(self) -> list[float]: ...
    def tell(self, x: list[float], y: float) -> None: ...
