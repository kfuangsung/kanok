"""Lai Kanok: fast retrieval and classic ML algorithms, written from scratch in Rust."""

from kanok._kanok import BM25, HNSW, __version__
from kanok.bayes_opt import BayesianOptimizer
from kanok.cluster import KMeans
from kanok.decomposition import PCA
from kanok.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from kanok.gaussian_process import GaussianProcessRegressor
from kanok.lightgbm import LGBMClassifier, LGBMRegressor
from kanok.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from kanok.manifold import TSNE, UMAP
from kanok.random_projection import GaussianRandomProjection, SparseRandomProjection
from kanok.retrieval import CosineIndex
from kanok.svm import SVC, SVR
from kanok.tree import DecisionTreeClassifier, DecisionTreeRegressor
from kanok.xgboost import XGBClassifier, XGBRegressor

__all__ = [
    "BM25",
    "BayesianOptimizer",
    "CosineIndex",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GaussianRandomProjection",
    "GaussianProcessRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "HNSW",
    "KMeans",
    "LGBMClassifier",
    "LGBMRegressor",
    "Lasso",
    "LinearRegression",
    "LogisticRegression",
    "PCA",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "Ridge",
    "SVC",
    "SVR",
    "SparseRandomProjection",
    "TSNE",
    "UMAP",
    "XGBClassifier",
    "XGBRegressor",
    "__version__",
]
