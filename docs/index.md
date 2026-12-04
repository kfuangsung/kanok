# 🔥 kanok

Fast retrieval and classic ML algorithms, written from scratch in 🦀 Rust, with 🐍 Python bindings.

```bash
pip install kanok
```

```python
import numpy as np
import kanok

X = np.random.default_rng(0).normal(size=(1_000, 32))
labels = kanok.KMeans(n_clusters=8, random_state=0).fit_predict(X)
map2d = kanok.PCA(n_components=2).fit_transform(X)
```

The estimators have scikit-learn's parameters and fitted attributes, and work with its pipelines,
`clone` and `GridSearchCV`. kanok itself needs only NumPy.

| | Area | Classes |
|---|---|---|
| 🔎 | [Retrieval](guide/retrieval.md) | `BM25`, `CosineIndex`, `HNSW` |
| 📈 | [Linear models](guide/linear.md) | `LinearRegression`, `Ridge`, `Lasso`, `LogisticRegression` |
| 🌳 | [Trees and ensembles](guide/trees.md) | decision trees, random forests, gradient boosting, XGBoost |
| 🧭 | [Support vector machines](guide/svm.md) | `SVC`, `SVR` |
| 🎯 | [Gaussian processes](guide/gaussian_processes.md) | `GaussianProcessRegressor`, `BayesianOptimizer` |
| 🧩 | [Clustering and dimensionality reduction](guide/unsupervised.md) | `KMeans`, `PCA`, random projections |
| 🗺️ | [Maps](guide/maps.md) | `TSNE`, `UMAP` |
| ⚡ | [On the GPU](guide/gpu.md) | `device="cuda"` |

Benchmarks and how results are checked:
[README](https://github.com/kfuangsung/kanok#benchmarks). Rust library:
[docs.rs/kanok-core](https://docs.rs/kanok-core).

These pages follow the `main` branch, so they can be slightly ahead of the version on PyPI.

```{toctree}
:hidden:

installation
```

```{toctree}
:hidden:
:caption: Guides

guide/retrieval
guide/linear
guide/trees
guide/svm
guide/gaussian_processes
guide/unsupervised
guide/maps
guide/gpu
```

```{toctree}
:hidden:
:caption: Reference

api/index
api/gpu
```

```{toctree}
:hidden:
:caption: Links

GitHub <https://github.com/kfuangsung/kanok>
PyPI <https://pypi.org/project/kanok/>
Rust docs <https://docs.rs/kanok-core>
```
