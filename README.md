<h1 align="center">🔥 kanok</h1>

<p align="center">
  <b>Fast retrieval and classic ML algorithms, written from scratch in 🦀 Rust, with 🐍 Python bindings.</b>
</p>

<p align="center">
  <a href="https://github.com/kfuangsung/kanok/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/kfuangsung/kanok/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://pypi.org/project/kanok/"><img alt="PyPI" src="https://img.shields.io/pypi/v/kanok?color=f59e0b&logo=pypi&logoColor=white"></a>
  <a href="https://kfuangsung.github.io/kanok/"><img alt="Docs" src="https://img.shields.io/badge/docs-kanok-c2410c?logo=readthedocs&logoColor=white"></a>
  <a href="https://crates.io/crates/kanok-core"><img alt="crates.io" src="https://img.shields.io/crates/v/kanok-core?color=ea580c&logo=rust"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white">
  <img alt="Rust 1.88+" src="https://img.shields.io/badge/rust-1.88%2B-b7410e?logo=rust">
  <img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-16a34a">
</p>

> 🎨 **Lai Kanok (ลายกนก)** is the flame-like pattern at the root of Thai ornamental art.
> Machine learning is about finding patterns in data.

## ✨ What's inside

| | Area | Algorithms | Status |
|---|---|---|---|
| 🔎 | **Retrieval** | BM25 keyword search, exact cosine top-k, HNSW approximate nearest neighbors | ✅ |
| 📈 | **Linear models** | least squares, Ridge, Lasso, logistic regression | ✅ |
| 🌳 | **Trees** | decision trees, random forests, gradient boosting, XGBoost's histogram algorithm, LightGBM's leaf-wise boosting | ✅ |
| 🧭 | **Support vector machines** | `SVC`, `SVR` (linear, RBF, polynomial, sigmoid kernels) | ✅ |
| 🎯 | **Gaussian processes** | GP regression, Bayesian optimization | ✅ |
| 🧩 | **Unsupervised** | k-means, PCA, random projections | ✅ |
| 🗺️ | **Maps** | t-SNE, UMAP | ✅ |
| ⚡ | **GPU** | CUDA versions of cosine search, k-means, PCA and UMAP's neighbor search | ✅ |

| 📦 Package | What it is |
|---|---|
| `kanok` | Python package (PyO3 bindings) |
| `kanok-core` | Rust library crate |
| `kanok-gpu` | Optional CUDA versions (Python package and Rust crate) |

### 🏁 Speed at a glance

On 16 threads, one machine, speed-up over the library named. 🟢 faster · ⚪ within the ±20% noise ·
🔴 slower. Details and every measurement are in [Benchmarks](#benchmarks).

| | Task | Compared with | Speed-up |
|---|---|---|---|
| 🔎 | BM25 top-10, 100 queries | bm25s | 🟢 14.0x |
| 🔎 | Cosine top-10, 100 queries | NumPy | 🟢 3.2x |
| 🔎 | HNSW build (1 thread) | hnswlib | 🔴 0.7x |
| 📈 | LogisticRegression fit | scikit-learn | 🟢 2.2x |
| 🌳 | RandomForestClassifier fit | scikit-learn, `n_jobs=-1` | 🟢 2.0x |
| 🌳 | GradientBoostingClassifier fit | scikit-learn | 🟢 5.8x |
| 🌳 | XGBRegressor fit, 750,000 x 20 | xgboost, its best thread count | 🟢 1.8x |
| 🌳 | XGBClassifier fit, 5 classes | xgboost, its best thread count | 🟢 1.3x |
| 🌳 | LGBMClassifier fit, 5 classes | lightgbm, its best thread count | 🟢 1.3x |
| 🌳 | LGBMRegressor fit, 750,000 x 20 | lightgbm, its best thread count | 🔴 0.8x |
| 🧭 | SVC RBF fit, 20,000 rows | scikit-learn (single-threaded) | 🟢 1.8x (🔴 0.6x on 1 thread) |
| 🎯 | GP fit, 2,000 rows | scikit-learn | 🟢 14x |
| 🗺️ | t-SNE fit, 10,000 rows of MNIST | scikit-learn | 🟢 4.5x |
| 🗺️ | UMAP fit, 10,000 rows of MNIST | umap-learn | ⚪ 0.9x |
| 🗺️ | UMAP fit, all 70,000 rows of MNIST | umap-learn | 🔴 0.6x |
| 🧩 | KMeans fit, k=100 | scikit-learn | ⚪ 1.2x |
| 🧩 | PCA fit, `covariance_eigh` | scikit-learn | 🔴 0.7x |
| ⚡ | Cosine top-10, 1,000,000 x 384, 1,024 queries, on a GPU | kanok on 16 threads | 🟢 4.2x |
| ⚡ | KMeans fit, 200,000 x 128, k=1,000, on a GPU | kanok on 16 threads | 🟢 8.1x |
| ⚡ | PCA fit, 100,000 x 1,024, 50 components, on a GPU | kanok on 16 threads | 🟢 8.4x |
| ⚡ | The same three on the same GPU | cuML | 🔴 0.5x · 🔴 0.7x · 🟢 3.1x |

<a id="installation"></a>

## 🚀 Installation

**Python** (3.10+; prebuilt wheels for Linux x86_64/aarch64, macOS arm64/x86_64 and Windows x64):

```bash
pip install kanok        # or: uv pip install kanok
```

**GPU** (optional; Linux x86_64, NVIDIA Ampere or newer, a driver for CUDA 13):

```bash
pip install kanok kanok-gpu     # about 540 MB with NVIDIA's kernel compiler
```

`kanok` needs only NumPy. On other platforms pip builds from source, which needs a Rust
toolchain (1.88+, via [rustup](https://rustup.rs)).

**Rust** (1.88+):

```bash
cargo add kanok-core
```

To build from a clone instead, see [Development](#development).

<a id="python"></a>

## 🐍 Python

📖 Guides and API reference: **[kfuangsung.github.io/kanok](https://kfuangsung.github.io/kanok/)**.

```python
import numpy as np
import kanok

# BM25 over pre-tokenized documents (Lucene IDF)
corpus = [["hello", "world"], ["i", "like", "pizza"], ["weather", "in", "thailand"]]
bm25 = kanok.BM25(corpus, k1=1.5, b=0.75)
bm25.get_scores(["pizza"])                          # ndarray (n_docs,)
idx, scores = bm25.top_k(["pizza", "weather"], 2)   # best first
idx, scores = bm25.top_k([["pizza"], ["hello"]], 2) # batch: (n_queries, k), in parallel

# Exact cosine top-k
emb = np.random.rand(10_000, 384).astype(np.float32)
index = kanok.CosineIndex(emb)
idx, sims = index.search(emb[0], 10)        # one query: (k,)
idx, sims = index.search(emb[:100], 10)     # batch: (100, k)

# HNSW approximate nearest neighbors; metric="cosine" (default) or "euclidean"
hnsw = kanok.HNSW(dim=384, m=16, ef_construction=200, seed=42)
hnsw.add(emb)                               # or add(emb, parallel=True): all cores
idx, sims = hnsw.search(emb[:100], 10, ef=64)  # higher ef: better recall, slower
```

💡 Heavy work releases the GIL. Inputs are cast to `float32`; results are `int64` indices and
scores sorted best first. Wrong dimensions or parameters raise `ValueError`.

<a id="linear-models"></a>

### 📈 Linear models

Same objectives, parameters and fitted attributes as scikit-learn, and they work with
`clone`, pipelines and `GridSearchCV` (kanok doesn't depend on scikit-learn).

```python
from kanok import LinearRegression, Ridge, Lasso, LogisticRegression

model = Lasso(alpha=0.1).fit(X, y)        # coordinate descent
model.coef_, model.intercept_, model.n_iter_
model.predict(X_test); model.score(X_test, y_test)   # R²

Ridge(alpha=1.0).fit(X, y)                 # Cholesky (SVD fallback)
LinearRegression().fit(X, y)               # least squares via QR + SVD
LinearRegression(solver="gd").fit(X, y)    # or gradient descent

clf = LogisticRegression(C=1.0).fit(X, labels)   # Newton's method; binary for now
clf.predict_proba(X_test)                  # (n, 2), columns in clf.classes_ order
```

Inputs are cast to `float64`. Iterative solvers that hit `max_iter` emit a `ConvergenceWarning`.

<a id="trees-and-ensembles"></a>

### 🌳 Trees and ensembles

scikit-learn's algorithms, parameter names and defaults; classifiers take any labels and any
number of classes. All accept `sample_weight`.

```python
from kanok import (DecisionTreeClassifier, RandomForestRegressor,
                   GradientBoostingClassifier)

tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10).fit(X, labels)
tree.predict_proba(X_test); tree.feature_importances_
tree.tree_.feature, tree.tree_.threshold     # node arrays named like scikit-learn's tree_

forest = RandomForestRegressor(n_estimators=200, random_state=0).fit(X, y)   # trees in parallel
gb = GradientBoostingClassifier(learning_rate=0.1, max_depth=3).fit(X, labels)
gb.decision_function(X_test); gb.train_score_
```

Features are cast to `float32` (as scikit-learn does for trees); NaN is rejected for now.
`random_state=None` draws a seed from NumPy's global RNG. Forests use all cores (limit with
`RAYON_NUM_THREADS`).

`XGBRegressor` and `XGBClassifier` are XGBoost's CPU `hist` algorithm with its parameter names and
defaults, and grow the same trees (see [How results are checked](#how-results-are-checked)). NaN
marks a missing value; each split learns which side those go to.

```python
from kanok import XGBClassifier

xgb = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.1, early_stopping_rounds=20)
xgb.fit(X, labels, sample_weight=w, eval_set=[(X_val, labels_val)])
xgb.best_iteration_, xgb.evals_result_, xgb.feature_importances_   # importances by gain
xgb.predict_proba(X_test)
```

Not included: ranking, `dart` and `gblinear`, categorical features, sparse input, custom
objectives, `grow_policy="lossguide"`, and reading or writing XGBoost's model files.

`LGBMRegressor` and `LGBMClassifier` are LightGBM's CPU `gbdt` with its parameter names and
defaults: trees grown leaf by leaf up to `num_leaves`, on bins found from the same sample of rows,
with bags, features and GOSS samples drawn by LightGBM's own random numbers. They grow the same
trees as lightgbm on one thread. Columns named in `categorical_feature` hold categories.

```python
from kanok import LGBMClassifier

lgbm = LGBMClassifier(n_estimators=500, num_leaves=31, early_stopping_round=20)
lgbm.fit(X, labels, eval_set=[(X_val, labels_val)], categorical_feature=[3, 7])
lgbm.best_iteration_, lgbm.evals_result_, lgbm.feature_importances_   # importances by split count
lgbm.predict_proba(X_test)
```

GOSS is `data_sample_strategy="goss"` (or `boosting_type="goss"`). Not included: `dart` and `rf`,
EFB (feature bundling, which changes speed but not the trees), ranking, custom objectives, linear
trees, monotone constraints, sparse input, and LightGBM's model files.

<a id="support-vector-machines"></a>

### 🧭 Support vector machines

scikit-learn's `SVC` and `SVR`: linear, RBF, polynomial and sigmoid kernels, any number of
classes (one-vs-one), `sample_weight` and `class_weight`. Scale the features first.

```python
from kanok import SVC, SVR

clf = SVC(C=1.0, kernel="rbf", gamma="scale").fit(X, labels)
clf.predict(X_test); clf.decision_function(X_test)
clf.support_vectors_, clf.dual_coef_, clf.intercept_

SVR(kernel="rbf", C=10.0, epsilon=0.1).fit(X, y).predict(X_test)
```

⚠️ **Differences from scikit-learn:** kernel values are `float64` (libsvm uses `float32`);
`support_` always indexes the `X` you passed (with zero sample weights, scikit-learn's counts only
the other rows); a kernel value that overflows is an error. Not supported: `probability`,
precomputed or callable kernels, sparse input.

<a id="gaussian-processes-and-bayesian-optimization"></a>

### 🎯 Gaussian processes and Bayesian optimization

```python
from kanok import BayesianOptimizer, GaussianProcessRegressor
from kanok.bayes_opt import minimize

gp = GaussianProcessRegressor("matern52", ard=True, noise=0.1, normalize_y=True).fit(X, y)
mean, std = gp.predict(X_test, return_std=True)
gp.variance_, gp.length_scale_, gp.noise_, gp.log_marginal_likelihood_value_

# Minimize an expensive function: each call is chosen by a Gaussian process
res = minimize(train_and_validate, [(1e-5, 1e-1, "log-uniform"), (0.0, 0.9)], n_calls=30)
res.x, res.fun

opt = BayesianOptimizer([(1e-5, 1e-1, "log-uniform"), (0.0, 0.9)])   # or run the loop yourself
x = opt.ask()
opt.tell(x, train_and_validate(x))
opt.best_x_, opt.best_y_
```

💡 The kernel has a fixed form, scikit-learn's `ConstantKernel * (RBF | Matern) + WhiteKernel`:
`"rbf"`, `"matern12"`, `"matern32"` or `"matern52"`, with one length scale or one per feature
(`ard=True`). Any hyperparameter can be held with `..._bounds="fixed"`. Choosing hyperparameters
is a nonconvex problem: kanok's optimizer (projected BFGS) and scikit-learn's (L-BFGS-B) can end
in different local maxima from the same start, so use `n_restarts_optimizer` when it matters.
Not supported: composed or custom kernels, several targets, `sample_y`, classification.

The optimizer models the values with a Matérn 5/2 kernel and picks the point with the largest
expected improvement (`acq_func="ei"`, maximized as its logarithm so it doesn't underflow) or the
lowest confidence bound (`"lcb"`). Pass `noise=0` for a deterministic function. Suggestions depend
only on the seed and the observations. Integer and categorical dimensions aren't supported.

<a id="clustering-and-dimensionality-reduction"></a>

### 🧩 Clustering and dimensionality reduction

```python
from kanok import KMeans, PCA, GaussianRandomProjection, SparseRandomProjection

km = KMeans(n_clusters=8, random_state=0).fit(X)      # k-means++ start, Lloyd iterations
km.labels_, km.cluster_centers_, km.inertia_
km.predict(X_new); km.transform(X_new)               # nearest center; distances to centers

pca = PCA(n_components=0.95).fit(X)                  # enough components for 95% of variance
Z = pca.transform(X); pca.explained_variance_ratio_
PCA(50, svd_solver="randomized").fit(X)               # or "full", "covariance_eigh", "auto"

rp = SparseRandomProjection(n_components="auto", eps=0.2).fit(X)   # Johnson–Lindenstrauss size
Z = rp.transform(X)
```

All three work in scikit-learn pipelines (`fit_transform`, `get_feature_names_out`).
Inputs are cast to `float64`.

<a id="maps"></a>

### 🗺️ Maps: t-SNE and UMAP

```python
from kanok import TSNE, UMAP

Y = TSNE(perplexity=30, random_state=0).fit_transform(X)        # scikit-learn's parameters

umap = UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit(X)
umap.embedding_                                                 # (n, 2) float32
umap.transform(X_new)                                           # place new rows
```

<p align="center">
  <img alt="Map of 17,452 newsgroup posts. Newsgroups on related topics lie next to each other: computers at the bottom left, sports at the right, religion at the top left; short or vague posts mix in the middle." src="https://raw.githubusercontent.com/kfuangsung/kanok/main/docs/images/document_map.png" width="760">
</p>

[`examples/document_map.py`](https://github.com/kfuangsung/kanok/blob/main/examples/document_map.py):
20 newsgroups → TF-IDF → kanok PCA (2.8 s) → kanok UMAP (4.4 s). Trustworthiness is 0.927 (against
the 100 PCA components, on 5,000 posts). The 10 nearest posts give the right newsgroup for 50% of
the posts on the 2-d map, 59% on the 100 components, and 20% on a 2-d PCA; the largest newsgroup is
5.5% of the posts. TF-IDF stands in for a neural embedding model; posts with little text land in the
middle.

⚠️ **Differences from the references:**

- `TSNE` in 3-D follows the true gradient of the KL divergence; scikit-learn's Barnes–Hut code
  uses another kernel exponent there, so 3-D maps differ. 2-D is the same.
- `UMAP` supports the parameters `n_neighbors`, `n_components`, `metric` (euclidean, cosine),
  `n_epochs`, `learning_rate`, `init`, `min_dist`, `spread`, `negative_sample_rate` and
  `random_state`, and umap-learn's classic layout. Without `random_state` all threads move points
  at once: faster, not reproducible.
- Maps aren't point-for-point equal to umap-learn's: the random numbers differ. Above 10,000
  rows, neighbors come from kanok's HNSW instead of pynndescent.
- Not supported: t-SNE `transform`, supervised or parametric UMAP, other metrics, sparse input.

<a id="gpu"></a>

### ⚡ On the GPU

With `kanok-gpu` installed, pass `device="cuda"`:

```python
index = kanok.CosineIndex(embeddings, device="cuda")     # exact search, the CPU's hits
KMeans(100, device="cuda").fit(X)                        # the CPU's labels from the same start
PCA(50, device="cuda").fit(X)                            # randomized solver, float32
UMAP(device="cuda").fit_transform(X)                     # exact neighbors; layout on the CPU
```

Arrays go in and come out as NumPy arrays. The first call of each kernel compiles it (0.3 to 1.2
seconds per algorithm). Small inputs are faster on the CPU: see the
[crossover](#benchmarks). The kernels are written in Rust with
[cuTile](https://github.com/NVIDIA/cuda-rust);
[how they work](https://github.com/kfuangsung/kanok/blob/main/crates/gpu/README.md) explains the
CUDA concepts in Python terms.

<a id="rust"></a>

## 🦀 Rust

```rust
use kanok_core::retrieval::{Bm25, CosineIndex, Hnsw};

let bm25 = Bm25::builder().k1(1.2).b(0.75).build(corpus);   // Vec<Vec<String>>
let hits: Vec<(usize, f64)> = bm25.top_k(&query, 10);

let index = CosineIndex::from_array(embeddings.view())?;   // ndarray::ArrayView2<f32>
let hits = index.search_batch(queries.view(), 10)?;

let mut hnsw = Hnsw::builder().m(16).ef_construction(200).build(dim)?;
hnsw.add(embeddings.view())?;
let hits = hnsw.search(query.view(), 10, 64)?;

use kanok_core::linear_model::{Lasso, LogisticRegression};

let model = Lasso::new().alpha(0.1).fit(x.view(), y.view())?;  // ndarray f64 views
let y_hat = model.predict(x_test.view())?;
let clf = LogisticRegression::new().c(1.0).fit(x.view(), labels01.view())?;

use kanok_core::ensemble::RandomForestClassifier;
use kanok_core::tree::{DecisionTreeRegressor, MaxFeatures};

let tree = DecisionTreeRegressor::new().max_depth(Some(6)).fit(x32.view(), y.view())?; // f32 X
let forest = RandomForestClassifier::new()
    .n_estimators(200)
    .max_features(MaxFeatures::Sqrt)
    .fit(x32.view(), classes.view())?;                   // labels 0..K as u32
let proba = forest.predict(x32_test.view())?;            // (n, K)

use kanok_core::xgboost::{XgbClassifier, XgbRegressor};

let xgb = XgbRegressor::new().max_depth(6).learning_rate(0.1).fit(x32.view(), y.view())?;
let y_hat = xgb.predict(x32_test.view())?;               // (n, 1); NaN in x32 = missing
let clf = XgbClassifier::new().early_stopping_rounds(Some(20))
    .fit_with(x32.view(), classes.view(), None, Some((x32_val.view(), classes_val.view())))?;

use kanok_core::lightgbm::{LgbmClassifier, LgbmRegressor, Sampling};

let lgbm = LgbmRegressor::new().num_leaves(63).categorical_feature(vec![3])
    .fit(x32.view(), y.view())?;                         // lgbm.predict(..) is (n, 1)
let goss = LgbmClassifier::new().data_sample_strategy(Sampling::Goss)
    .fit(x32.view(), classes.view())?;                   // predict gives (n, K) probabilities

use kanok_core::cluster::KMeans;
use kanok_core::decomposition::{NComponents, Pca};

let km = KMeans::new(8).random_state(0).fit(x.view())?;   // km.labels, km.centers
let pca = Pca::new(NComponents::Count(50)).fit(x.view())?;
let z = pca.transform(x.view())?;

use kanok_core::manifold::{Metric, Tsne, Umap};

let tsne = Tsne::new().perplexity(30.).fit(x.view())?;     // tsne.embedding, tsne.kl_divergence
let umap = Umap::new().metric(Metric::Cosine).fit(x.view())?;
let placed = umap.transform(x_new.view())?;

use kanok_core::svm::{Kernel, Svc, Svr};

let svc = Svc::new().kernel(Kernel::Rbf { gamma: 0.1 }).fit(x.view(), classes.view())?;
let svr = Svr::new().kernel(Kernel::Linear).epsilon(0.1).fit(x.view(), y.view())?;

use kanok_core::bayes_opt::{BayesOpt, Dimension};

let mut opt = BayesOpt::new(vec![Dimension::log_uniform(1e-5, 1e-1)]);
let x = opt.ask()?;
opt.tell(&x, train_and_validate(&x))?;

use kanok_core::gaussian_process::{GaussianProcessRegressor, Kernel};

let gp = GaussianProcessRegressor::new(Kernel::Matern52).ard(true).fit(x.view(), y.view())?;
let (mean, std) = gp.predict_std(x_test.view(), true)?;
```

<a id="how-results-are-checked"></a>

## ✅ How results are checked

| Algorithm | Reference | Check |
|---|---|---|
| BM25 | plain-Python Lucene BM25; `bm25s` (`method="lucene"`) | exact match (1e-12); bm25s drops the constant `(k1 + 1)` factor, so kanok = `(k1 + 1)` × bm25s and rankings are identical |
| Cosine top-k | NumPy (`normalize → @ → argsort`) | same indices, scores within 1e-5 |
| HNSW | exact search (`CosineIndex`); `hnswlib` with the same parameters | recall@10 ≥ 0.95 in tests; recall matches hnswlib at every `ef` |
| LinearRegression, Ridge | scikit-learn (incl. collinear columns, n < d, no intercept) | coefficients within 1e-9 (1e-8 for collinear / wide data) |
| Lasso | scikit-learn, same `alpha`/`tol` | coefficients within 1e-8, same zero pattern; same iteration count at default `tol` |
| LogisticRegression | scikit-learn (L-BFGS) at `tol=1e-10` | coefficients and probabilities within 1e-6, same predictions |
| Gradient-descent solvers | the direct solvers above | within 1e-5 to 1e-6 |
| Decision trees | scikit-learn, every criterion, with/without `sample_weight` | node by node: same features, thresholds, children, sample counts; values and importances within 1e-12 |
| Random forests | scikit-learn | without bootstrap or feature sampling: equal to 1e-12; otherwise held-out score within 0.02 (mean of 3 seeds), importances within 0.02 |
| Gradient boosting | scikit-learn (regression, binary and 3-class) | predictions, probabilities, `decision_function` and `train_score_` within 1e-8 (observed ~1e-14) |
| XGBRegressor, XGBClassifier | xgboost 3.4, `tree_method="hist"` (regression, binary and 3-class; with NaN, weights, each regularizer, `max_bin`) | features with at most `max_bin` distinct values: node by node, the same features and thresholds, the same default directions where rows are missing, gains and covers within 1e-4 (relative), leaf values within 1e-3 (relative); predictions within 1e-4 (relative) and probabilities within 1e-5; early stopping at the same round. Other data: held-out score, mean of 3 seeds, no worse beyond 0.01 (also with row and feature sampling). The same model on 1 and 7 threads |
| LGBMRegressor, LGBMClassifier | lightgbm 4.7, `n_jobs=1` (regression, binary, 3 and 4 classes; with NaN, weights, each regularizer, `max_bin`, `max_depth`, bagging, `colsample_bytree`, `subsample_for_bin`, categorical features, GOSS, early stopping) | node by node: the same features, thresholds or category sets, row counts and default directions where rows are missing; gains within 1e-4 (relative), leaf values within 1e-6; predictions within 1e-9 (relative); early stopping at the same round with the same losses. The same model on 1 and 7 threads |
| SVC, SVR | the optimality conditions in float64, at `tol=1e-9` | feasible; KKT violation below 2e-9 (SVR residuals within 5e-9); relative duality gap below 1e-8 (not for sigmoid, which isn't positive semidefinite); SVC's dual objective at least as good as scikit-learn's |
| SVC, SVR | scikit-learn (4 kernels, weights; SVC: 2 and 3 classes) | decision values and predictions within 1e-4 (1e-3 linear); libsvm's `float32` kernel limits the comparison |
| GaussianProcessRegressor, given hyperparameters | scikit-learn (4 kernels, with/without per-feature length scales, noise, `normalize_y`) | mean within 1e-8 and variances within 1e-9 (relative to the scale of `y`); likelihood within 1e-8, its gradient within 1e-7 (relative) or 1e-6 (absolute); gradients also against central differences |
| GaussianProcessRegressor, fitted | scikit-learn from the same start | projected gradient below 0.01; likelihood at least scikit-learn's − 1e-3 on the test data |
| BayesianOptimizer | mpmath (60 digits); Branin, Hartmann-6 | log EI within 1e-12 from z = 10 to −1e8; median regret over 5 seeds below a threshold and well below random search's; replaying observations gives the same suggestion |
| KMeans | scikit-learn, same starting centers (incl. weights, an empty cluster) | same labels and `n_iter_`, centers within 1e-10 (observed ~1e-15); k-means++ / random: best of 10 within 1% inertia |
| PCA | scikit-learn's same solver (`full`, `covariance_eigh`), tall / wide / square | same signs; components within 1e-8 (observed ~1e-15), variances within 1e-8; `randomized` within 1e-6 of the exact answer on a decaying spectrum |
| TSNE | scikit-learn | exact and Barnes–Hut divergence and gradient at fixed maps; gradient against central differences; 300 exact steps from the same start within 1e-5 or 1e-4 (observed below 1e-7) at settings where the path isn't chaotic; digits: mean KL divergence over 3 seeds within 0.03 of scikit-learn's and trustworthiness within 0.003 |
| UMAP | umap-learn 0.6, given the same exact neighbors | bandwidths within 1e-3 and graph weights within 1e-3 (it works in `float32`), curve `a, b` within 1e-5; trustworthiness and label accuracy on digits, mean of 3 seeds, no worse beyond 0.005 and 0.01 |
| HNSW, Euclidean and parallel build | exact search | recall@10 ≥ 0.95; the parallel graph is the same on 1 and 7 threads |
| kanok-gpu | kanok on the CPU (tests run on a GPU before each release; CI has none) | search: the same hits and scores as scoring every row; k-means from given centers: same labels and `n_iter_`, centers within 1e-9 of the data's scale; PCA: singular values within 1e-4 of the largest, components' cosine above 0.9999; UMAP up to 10,000 rows: the same map |
| Random projections | scikit-learn | same Johnson–Lindenstrauss size; entry distributions and density; >99% of distances within (1 ± ε) |

The umap-learn, xgboost and lightgbm tests run on one CI job (Ubuntu, Python 3.13) and are skipped without them.

`rank_bm25.BM25Okapi` uses a different IDF (with an epsilon floor), so it appears only in the
speed benchmark.

Tree tests have one known source of difference: when two splits of a node are exactly as good,
scikit-learn keeps the first in a random feature order and kanok the lowest feature index. Ties
are common in small nodes, so the tests compare the trees node by node and require any differing
split to be a genuine tie; the exact tests use settings without ties.

XGBoost's trees match kanok's only where both cut features into the same bins. With more than
`max_bin` distinct values, XGBoost places the cuts with an approximate sketch and kanok at exact
quantiles, so the trees differ and the held-out scores are compared. Row and feature sampling
draw differently. When a node has no missing values, XGBoost's default direction there is decided
by rounding, so it is compared only where rows are missing.

LightGBM's trees match kanok's on any data, as long as lightgbm runs on one thread: with more, it
adds up histograms and draws GOSS samples per block of rows, which depends on its thread count.
kanok sums as lightgbm does on one thread, whatever its own thread count. As with XGBoost, where a
node has no missing values, LightGBM's default direction is decided by rounding.

<a id="benchmarks"></a>

## 🏁 Benchmarks

Intel i5-13400F (10 cores, 16 threads), Linux, NumPy 2.5 (OpenBLAS), scikit-learn 1.9. Best of
7 runs (3 for builds and fits); numbers move by about ±20% between runs.
Reproduce with `python crates/python/bench/bench_vs_python.py`; Rust-only numbers with
`cargo bench -p kanok-core`.

🟢 faster than the baseline · ⚪ 0.8x to 1.2x, within noise · 🔴 slower.

<details open>
<summary><b>📊 Retrieval, linear models, trees, clustering, PCA</b></summary>

| Task | Baseline | kanok | Speed-up |
|---|---|---|---|
| BM25, 50,000 docs: build | rank_bm25: 590.1 ms | 378.0 ms | 🟢 1.6x |
| BM25, 50,000 docs: top-10 for 100 queries | rank_bm25: 2,779.0 ms | 1.8 ms | 🟢 1,528x |
| BM25, 50,000 docs: top-10 for 100 queries | bm25s: 25.4 ms | 1.8 ms | 🟢 14.0x |
| Cosine top-10, 100,000 x 384: 1 query | NumPy: 2.5 ms | 2.4 ms | ⚪ 1.1x |
| Cosine top-10, 100,000 x 384: 100 queries | NumPy: 54.2 ms | 16.8 ms | 🟢 3.2x |
| HNSW ef=16 (recall@10 0.995), 50,000 x 128 clustered, 1000 queries | kanok exact: 41.4 ms | 2.7 ms | 🟢 15.1x |
| HNSW ef=64 (recall@10 1.000), 50,000 x 128 clustered, 1000 queries | kanok exact: 41.4 ms | 6.5 ms | 🟢 6.4x |
| HNSW build, 50,000 x 128 (1 thread) | hnswlib: 6,073.8 ms | 9,107.2 ms | 🔴 0.7x |
| HNSW ef=16, 1000 queries (hnswlib recall@10 0.978) | hnswlib: 2.0 ms | 2.8 ms | 🔴 0.7x |
| HNSW ef=64, 1000 queries (hnswlib recall@10 1.000) | hnswlib: 3.9 ms | 5.4 ms | 🔴 0.7x |
| LinearRegression fit, 100,000 x 100 (max coef diff 2.8e-13) | scikit-learn: 446.2 ms | 207.5 ms | 🟢 2.2x |
| Ridge fit, 100,000 x 100 (max coef diff 1.6e-12) | scikit-learn: 58.4 ms | 41.3 ms | 🟢 1.4x |
| Lasso alpha=1 fit, 100,000 x 100 (max coef diff 1.4e-14) | scikit-learn: 54.7 ms | 51.5 ms | ⚪ 1.1x |
| LogisticRegression fit, 100,000 x 100 (max coef diff 1.0e-04) | scikit-learn: 673.2 ms | 311.1 ms | 🟢 2.2x |
| DecisionTreeRegressor fit, 100,000 x 20 (R² 0.795 vs 0.792) | scikit-learn: 1,190.8 ms | 609.4 ms | 🟢 2.0x |
| DecisionTreeClassifier fit, 100,000 x 20 (accuracy 0.922 vs 0.925) | scikit-learn: 1,620.9 ms | 474.6 ms | 🟢 3.4x |
| RandomForestRegressor(100) fit, 20,000 x 20 (R² 0.886 vs 0.884) | scikit-learn n_jobs=-1: 1,185.8 ms | 776.4 ms | 🟢 1.5x |
| RandomForestRegressor(100) fit, 20,000 x 20 (R² 0.886 vs 0.884) | scikit-learn n_jobs=1: 10.6 s | 768.9 ms | 🟢 13.8x |
| RandomForestClassifier(100) fit, 20,000 x 20 (accuracy 0.957 vs 0.960) | scikit-learn n_jobs=-1: 343.6 ms | 169.6 ms | 🟢 2.0x |
| RandomForestClassifier(100) fit, 20,000 x 20 (accuracy 0.957 vs 0.960) | scikit-learn n_jobs=1: 2,985.2 ms | 166.9 ms | 🟢 17.9x |
| GradientBoostingRegressor(100) fit, 20,000 x 20 (R² 0.946 vs 0.946) | scikit-learn: 5,392.7 ms | 911.9 ms | 🟢 5.9x |
| GradientBoostingClassifier(100) fit, 20,000 x 20 (accuracy 0.930 vs 0.930) | scikit-learn: 5,461.2 ms | 943.9 ms | 🟢 5.8x |
| GradientBoostingClassifier(100) fit, 20,000 x 20 (accuracy 0.930 vs 0.959) | HistGradientBoosting (different algorithm): 240.8 ms | 960.4 ms | 🔴 0.3x |
| KMeans k=8 fit, 100,000 x 50 (inertia ratio 0.980) | scikit-learn: 163.7 ms | 59.0 ms | 🟢 2.8x |
| KMeans k=100 fit, 100,000 x 50 (inertia ratio 1.000) | scikit-learn: 1,215.7 ms | 1,007.2 ms | ⚪ 1.2x |
| PCA covariance_eigh fit, 100,000 x 200, 20 components (max component diff 1e-14) | scikit-learn: 48 ms | 69 ms | 🔴 0.7x |
| PCA full fit, 100,000 x 200, 20 components (max component diff 3e-14) | scikit-learn: 774 ms | 510 ms | 🟢 1.5x |
| PCA randomized fit, 100,000 x 200, 20 components (max component error 7e-03 vs 4e-03) | scikit-learn: 891 ms | 418 ms | 🟢 2.1x |
| GaussianRandomProjection fit + transform, 10,000 x 1024 -> 256 | scikit-learn: 30.8 ms | 24.7 ms | ⚪ 1.2x |
| SparseRandomProjection fit + transform, 10,000 x 1024 -> 256 | scikit-learn: 157.4 ms | 12.7 ms | 🟢 12.4x |

</details>

<details>
<summary><b>🌲 XGBoost</b></summary>

**XGBRegressor and XGBClassifier** against xgboost 3.4.1 (`tree_method="hist"`), both at their
defaults (100 rounds, depth 6, 256 bins). Data: `make_friedman1` with noise 1 and
`make_classification`, 25% held out; the size given is the training set's. Fit includes binning.
Minimum of 3 runs alternating between the libraries after a warm-up, with a 0.5 s pause before
each. "All threads" is kanok on 16 threads against xgboost's best of 16, 10 (physical cores) and 6
(performance cores); "1 thread" sets `RAYON_NUM_THREADS=1` and `n_jobs=1`. The speed-up is xgboost's
time over kanok's. In brackets: R² for regression, accuracy for classification (kanok vs xgboost).

| Task | xgboost, all threads | kanok, all threads | xgboost, 1 thread | kanok, 1 thread |
|---|---|---|---|---|
| Regression fit, 15,000 x 20 (0.9363 vs 0.9361) | 100 ms | 🟢 73 ms (1.4x) | 336 ms | 🟢 148 ms (2.3x) |
| Regression predict, 15,000 x 20 | 2.3 ms | 🟢 1.3 ms (1.7x) | 12.2 ms | 🟢 7.4 ms (1.6x) |
| Binary fit, 15,000 x 20 (0.9374 vs 0.9346) | 89 ms | 🟢 71 ms (1.3x) | 273 ms | 🟢 135 ms (2.0x) |
| Binary predict, 15,000 x 20 | 2.5 ms | 🟢 1.6 ms (1.6x) | 12.1 ms | 🟢 7.2 ms (1.7x) |
| Regression fit, 75,000 x 50 (0.9475 vs 0.9470) | 469 ms | 🟢 205 ms (2.3x) | 1,725 ms | 🟢 834 ms (2.1x) |
| Regression predict, 75,000 x 50 | 9.0 ms | 🟢 5.8 ms (1.6x) | 61 ms | 🟢 38 ms (1.6x) |
| Binary fit, 75,000 x 50 (0.9478 vs 0.9463) | 484 ms | 🟢 211 ms (2.3x) | 1,691 ms | 🟢 855 ms (2.0x) |
| Binary predict, 75,000 x 50 | 9.9 ms | 🟢 6.8 ms (1.4x) | 63 ms | 🟢 39 ms (1.6x) |
| Regression fit, 750,000 x 20 (0.9539 vs 0.9535) | 1,247 ms | 🟢 678 ms (1.8x) | 5,251 ms | 🟢 3,843 ms (1.4x) |
| Regression predict, 750,000 x 20 | 80 ms | 🟢 49 ms (1.6x) | 588 ms | 🟢 361 ms (1.6x) |
| Binary fit, 750,000 x 20 (0.9475 vs 0.9478) | 1,367 ms | 🟢 690 ms (2.0x) | 5,561 ms | 🟢 3,669 ms (1.5x) |
| Binary predict, 750,000 x 20 | 82 ms | 🟢 57 ms (1.5x) | 577 ms | 🟢 364 ms (1.6x) |
| Regression fit, 75,000 x 500 (0.9449 vs 0.9454) | 4,545 ms | 🟢 1,491 ms (3.0x) | 18.1 s | 🟢 9.1 s (2.0x) |
| Regression predict, 75,000 x 500 | 17.6 ms | 🟢 9.9 ms (1.8x) | 109 ms | 🟢 56 ms (2.0x) |
| Binary fit, 75,000 x 500 (0.9345 vs 0.9364) | 4,557 ms | 🟢 1,471 ms (3.1x) | 17.9 s | 🟢 9.0 s (2.0x) |
| Binary predict, 75,000 x 500 | 23.7 ms | 🟢 10.6 ms (2.2x) | 116 ms | 🟢 56 ms (2.1x) |
| 5 classes fit, 75,000 x 20 (0.8377 vs 0.8355) | 873 ms | 🟢 677 ms (1.3x) | 2,917 ms | 🟢 1,825 ms (1.6x) |
| 5 classes predict, 75,000 x 20 | 53 ms | 🟢 27 ms (2.0x) | 293 ms | 🟢 176 ms (1.7x) |

</details>

<details>
<summary><b>🌿 LightGBM</b></summary>

**LGBMRegressor and LGBMClassifier** against lightgbm 4.7.0 (`boosting_type="gbdt"`), both at their
defaults (100 rounds, 31 leaves, 255 bins). Same data, runs and thread settings as XGBoost above:
"all threads" is kanok on 16 threads against lightgbm's best of 16, 10 and 6; "1 thread" sets
`RAYON_NUM_THREADS=1` and `n_jobs=1`. The speed-up is lightgbm's time over kanok's. Both grow the
same trees, so the held-out score (in brackets: R² or accuracy) is the same.

| Task | lightgbm, all threads | kanok, all threads | lightgbm, 1 thread | kanok, 1 thread |
|---|---|---|---|---|
| Regression fit, 15,000 x 20 (0.9477, both) | 67 ms | 🔴 99 ms (0.7x) | 193 ms | ⚪ 200 ms (1.0x) |
| Regression predict, 15,000 x 20 | 8.6 ms | 🟢 5.8 ms (1.5x) | 64 ms | ⚪ 63 ms (1.0x) |
| Binary fit, 15,000 x 20 (0.9340, both) | 74 ms | 🔴 100 ms (0.7x) | 216 ms | ⚪ 203 ms (1.1x) |
| Binary predict, 15,000 x 20 | 9.3 ms | 🟢 5.8 ms (1.6x) | 62 ms | ⚪ 63 ms (1.0x) |
| Regression fit, 75,000 x 50 (0.9539, both) | 359 ms | ⚪ 335 ms (1.1x) | 1,457 ms | 🟢 1,192 ms (1.2x) |
| Regression predict, 75,000 x 50 | 48 ms | 🟢 28 ms (1.7x) | 330 ms | ⚪ 329 ms (1.0x) |
| Binary fit, 75,000 x 50 (0.9352, both) | 401 ms | ⚪ 343 ms (1.2x) | 1,611 ms | 🟢 1,238 ms (1.3x) |
| Binary predict, 75,000 x 50 | 54 ms | 🟢 31 ms (1.7x) | 354 ms | ⚪ 365 ms (1.0x) |
| Regression fit, 750,000 x 20 (0.9557, both) | 967 ms | 🔴 1,175 ms (0.8x) | 5,557 ms | ⚪ 4,990 ms (1.1x) |
| Regression predict, 750,000 x 20 | 366 ms | 🟢 267 ms (1.4x) | 3,463 ms | ⚪ 3,563 ms (1.0x) |
| Binary fit, 750,000 x 20 (0.9300, both) | 1,056 ms | ⚪ 1,140 ms (0.9x) | 6,096 ms | 🟢 5,011 ms (1.2x) |
| Binary predict, 750,000 x 20 | 371 ms | 🟢 277 ms (1.3x) | 3,173 ms | ⚪ 3,549 ms (0.9x) |
| Regression fit, 75,000 x 500 (0.9537, both) | 2,746 ms | 🟢 2,030 ms (1.4x) | 16.3 s | ⚪ 13.8 s (1.2x) |
| Regression predict, 75,000 x 500 | 51 ms | 🟢 30 ms (1.7x) | 371 ms | ⚪ 344 ms (1.1x) |
| Binary fit, 75,000 x 500 (0.9358, both) | 3,121 ms | 🟢 2,091 ms (1.5x) | 16.2 s | ⚪ 14.2 s (1.1x) |
| Binary predict, 75,000 x 500 | 56 ms | 🟢 40 ms (1.4x) | 405 ms | ⚪ 429 ms (0.9x) |
| 5 classes fit, 75,000 x 20 (0.8230, both) | 601 ms | 🟢 452 ms (1.3x) | 2,436 ms | ⚪ 2,407 ms (1.0x) |
| 5 classes predict, 75,000 x 20 | 168 ms | 🟢 104 ms (1.6x) | 1,507 ms | ⚪ 1,345 ms (1.1x) |

</details>

<details>
<summary><b>🧭 Support vector machines</b></summary>

**Support vector machines** on 20 features. libsvm is single-threaded, so kanok's times are given
for 16 threads and for one. Minimum of 3–5 runs alternating between the libraries (medians are
within 5%); the speed-up is scikit-learn's time over kanok's.

| Task | scikit-learn | kanok, 16 threads | kanok, 1 thread |
|---|---|---|---|
| SVC rbf fit, 2,000 rows | 28 ms | ⚪ 25 ms (1.1x) | ⚪ 35 ms (0.8x) |
| SVC rbf fit, 10,000 rows | 390 ms | 🟢 266 ms (1.5x) | 🔴 602 ms (0.6x) |
| SVC rbf fit, 20,000 rows | 1,479 ms | 🟢 825 ms (1.8x) | 🔴 2,334 ms (0.6x) |
| SVC linear fit, 2,000 rows | 174 ms | ⚪ 200 ms (0.9x) | 🔴 239 ms (0.7x) |
| SVC linear fit, 10,000 rows | 6,656 ms | ⚪ 7,257 ms (0.9x) | ⚪ 7,845 ms (0.9x) |
| SVR rbf fit, 2,000 rows | 74 ms | ⚪ 65 ms (1.1x) | 🔴 109 ms (0.7x) |
| SVR rbf fit, 10,000 rows | 1,921 ms | 🟢 1,383 ms (1.4x) | 🔴 2,715 ms (0.7x) |
| SVC rbf predict, 10,000 rows | 544 ms | 🟢 26 ms (21x) | 🟢 176 ms (3.1x) |
| SVC linear predict, 10,000 rows | 616 ms | 🟢 47 ms (13x) | 🟢 314 ms (2.0x) |
| SVR rbf predict, 10,000 rows | 2,500 ms | 🟢 115 ms (22x) | 🟢 788 ms (3.2x) |

</details>

<details>
<summary><b>🎯 Gaussian processes</b></summary>

**Gaussian processes** on 5 features (Matérn 5/2, one length scale per feature). Minimum of 3–7
runs alternating between the libraries. Each library on 16 threads, then on one
(`OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1`); the speed-up is scikit-learn's time over kanok's.

| Task | scikit-learn, 16 threads | kanok, 16 threads | scikit-learn, 1 thread | kanok, 1 thread |
|---|---|---|---|---|
| Likelihood + gradient, 200 rows | 5.6 ms | 🟢 0.8 ms (7.2x) | 5.4 ms | 🟢 0.9 ms (6.0x) |
| Likelihood + gradient, 1,000 rows | 156 ms | 🟢 24 ms (6.4x) | 164 ms | 🟢 31 ms (5.3x) |
| Likelihood + gradient, 2,000 rows | 572 ms | 🟢 52 ms (11x) | 756 ms | 🟢 182 ms (4.2x) |
| Fit, 200 rows (log likelihood −0.06) | 401 ms | 🟢 15 ms (27x) | 282 ms | 🟢 22 ms (13x) |
| Fit, 1,000 rows (log likelihood −0.9) | 9.3 s | 🟢 0.56 s (17x) | 8.9 s | 🟢 0.75 s (12x) |
| Fit, 2,000 rows (same log likelihood) | 28.3 s | 🟢 2.0 s (14x) | 37.0 s | 🟢 8.6 s (4.3x) |
| Predict with std, 5,000 rows, 200 training | 22 ms | 🟢 2.1 ms (10x) | 22 ms | 🟢 12 ms (1.8x) |
| Predict with std, 5,000 rows, 1,000 training | 108 ms | 🟢 22 ms (4.9x) | 162 ms | 🟢 124 ms (1.3x) |
| Predict with std, 5,000 rows, 2,000 training | 251 ms | 🟢 83 ms (3.0x) | 463 ms | ⚪ 444 ms (1.0x) |

</details>

<details>
<summary><b>🗺️ t-SNE and UMAP</b></summary>

**t-SNE and UMAP** on the scikit-learn digits and MNIST, with scikit-learn 1.9, openTSNE 1.0.4 and
umap-learn 0.6, each with its defaults. numba is compiled beforehand. Minimum of 3 rounds in which
the libraries take turns (all of MNIST: 2 rounds for UMAP, 1 for t-SNE), on 16 threads and then on
one; the speed-up is the other library's time over kanok's. scikit-learn wasn't run on all of
MNIST. `OMP_WAIT_POLICY=passive` is set, which the other libraries need (see the notes).

| Task | Other library | Its time, 16 threads | kanok, 16 threads | Its time, 1 thread | kanok, 1 thread |
|---|---|---|---|---|---|
| t-SNE, digits, 1,797 x 64 | scikit-learn | 1.75 s | 🟢 0.50 s (3.5x) | 4.4 s | 🟢 1.3 s (3.5x) |
| t-SNE, digits, 1,797 x 64 | openTSNE | 1.19 s | 🟢 0.50 s (2.4x) | 3.6 s | 🟢 1.3 s (2.9x) |
| t-SNE, MNIST, 10,000 x 784 | scikit-learn | 12.7 s | 🟢 2.9 s (4.5x) | 40.6 s | 🟢 14.3 s (2.8x) |
| t-SNE, MNIST, 10,000 x 784 | openTSNE | 22.0 s | 🟢 2.9 s (7.7x) | 27.4 s | 🟢 14.3 s (1.9x) |
| t-SNE, MNIST, 70,000 x 784 | openTSNE | 54.9 s | ⚪ 48.8 s (1.1x) | 121 s | 🔴 273 s (0.4x) |
| UMAP, digits, 1,797 x 64 | umap-learn | 0.31 s | 🟢 0.24 s (1.3x) | 1.4 s | 🟢 0.96 s (1.5x) |
| UMAP, MNIST, 10,000 x 784 | umap-learn | 1.25 s | ⚪ 1.39 s (0.9x) | 7.5 s | ⚪ 9.2 s (0.8x) |
| UMAP, MNIST, 70,000 x 784 | umap-learn | 5.1 s | 🔴 8.6 s (0.6x) | 27.1 s | 🔴 52.5 s (0.5x) |
| UMAP, seeded, digits, 1,797 x 64 | umap-learn | 1.45 s | 🟢 0.95 s (1.5x) | 1.4 s | 🟢 0.95 s (1.5x) |
| UMAP, seeded, MNIST, 10,000 x 784 | umap-learn | 7.7 s | 🟢 6.1 s (1.3x) | 7.7 s | ⚪ 9.1 s (0.8x) |
| UMAP, seeded, MNIST, 70,000 x 784 | umap-learn | 26.7 s | ⚪ 22.6 s (1.2x) | 27.1 s | 🔴 52.4 s (0.5x) |
| UMAP transform, 1,000 new rows on 10,000 | umap-learn | 0.21 s | ⚪ 0.24 s (0.9x) | 0.21 s | 🔴 0.53 s (0.4x) |
| Neighbor search alone, 15 per row, 70,000 x 784 | pynndescent | 0.55 s (recall 0.992) | 🔴 6.4 s (0.1x, recall 0.998) | 3.1 s (recall 0.990) | 🔴 36.1 s (0.1x, recall 0.998) |

Quality, 16 threads, up to 5,000 sampled rows: the share of a row's 15 nearest neighbors that are
still among its 15 nearest on the map, and how often a 5-nearest-neighbor label on the map is right.

| Map | kanok | Others |
|---|---|---|
| t-SNE, digits | 0.592 / 0.983 | scikit-learn 0.592 / 0.983, openTSNE 0.592 / 0.984 |
| t-SNE, MNIST 10,000 | 0.411 / 0.921 | scikit-learn 0.411 / 0.922, openTSNE 0.409 / 0.923 |
| t-SNE, MNIST 70,000 | 0.352 / 0.960 | openTSNE 0.352 / 0.962 |
| UMAP, digits | 0.538 / 0.981 | umap-learn 0.535 / 0.983 |
| UMAP, MNIST 10,000 | 0.276 / 0.894 | umap-learn 0.275 / 0.897 |
| UMAP, MNIST 70,000 | 0.120 / 0.948 | umap-learn 0.120 / 0.948 |

</details>

<details>
<summary><b>⚡ GPU</b></summary>

kanok on 16 threads and kanok-gpu on an RTX 3060 (12 GB), with cuML 26.10 and CuPy 14.2 (cuBLAS) on the
same GPU. Times are in ms and **include moving inputs to the GPU and results back**; kernels are already
compiled. Minimum, median in parentheses. kanok gets float64 for k-means, PCA and UMAP, cuML float32,
which it computes in. The last column is kanok-gpu against kanok on the CPU (NumPy for the matrix
product). Script: `crates/gpu-python/bench/bench_gpu.py`.

**Cosine top-10**, 384 dimensions, clustered data:

| | CPU | kanok-gpu | cuML | GPU vs CPU |
|---|---|---|---|---|
| 10,000 rows: build | 3.66 (3.73) | 3.59 (3.93) | 2.18 (2.19) | ⚪ 1.0x |
| 10,000 rows, 1 query | 0.08 (0.16) | 0.29 (0.34) | 0.42 (0.44) | 🔴 0.3x |
| 10,000 rows, 100 queries | 2.30 (2.60) | 0.83 (1.03) | 0.89 (1.27) | 🟢 2.8x |
| 10,000 rows, 1,024 queries | 23 (23) | 5.26 (5.41) | 3.08 (3.12) | 🟢 4.3x |
| 98,304 rows: build | 67 (68) | 45 (46) | 15 (15) | 🟢 1.5x |
| 98,304 rows, 1 query | 2.25 (2.34) | 2.69 (2.70) | 1.29 (1.30) | ⚪ 0.8x |
| 98,304 rows, 100 queries | 16 (17) | 5.41 (5.44) | 3.76 (3.81) | 🟢 2.9x |
| 98,304 rows, 1,024 queries | 148 (149) | 36 (37) | 18 (18) | 🟢 4.1x |
| 1,000,000 rows: build | 672 (676) | 396 (413) | 142 (142) | 🟢 1.7x |
| 1,000,000 rows, 1 query | 22 (22) | 19 (20) | 9.83 (9.85) | ⚪ 1.1x |
| 1,000,000 rows, 100 queries | 142 (144) | 41 (44) | 27 (27) | 🟢 3.4x |
| 1,000,000 rows, 1,024 queries | 1,295 (1,317) | 307 (309) | 164 (164) | 🟢 4.2x |

**k-means**, 10 iterations; inertia is relative to the CPU's. cuML's seeding is another algorithm
(k-means||):

| | CPU | kanok-gpu | cuML | GPU vs CPU |
|---|---|---|---|---|
| 10,000 x 32, k=20, given centers | 2.12 (2.24) | 3.60 (3.68), inertia 1.0000 | 3.13 (3.32), inertia 1.0000 | 🔴 0.6x |
| 10,000 x 32, k=20, k-means++ | 5.54 (6.21) | 7.18 (7.50), inertia 1.0000 | 7.31 (7.33), inertia 0.9301 | ⚪ 0.8x |
| 100,000 x 64, k=100, given centers | 88 (93) | 33 (35), inertia 1.0000 | 25 (27), inertia 1.0000 | 🟢 2.6x |
| 100,000 x 64, k=100, k-means++ | 384 (396) | 114 (123), inertia 1.0000 | 83 (89), inertia 1.0300 | 🟢 3.4x |
| 1,000,000 x 64, k=100, given centers | 813 (818) | 300 (308), inertia 1.0000 | 230 (231), inertia 1.0000 | 🟢 2.7x |
| 1,000,000 x 64, k=100, k-means++ | 4,294 (4,320) | 1,063 (1,087), inertia 1.0000 | 698 (699), inertia 1.0085 | 🟢 4.0x |
| 200,000 x 128, k=1,000, given centers | 2,517 (2,525) | 312 (316), inertia 1.0000 | 229 (230), inertia 1.0000 | 🟢 8.1x |
| 200,000 x 128, k=1,000, k-means++ | 11,958 (11,997) | 2,572 (2,589), inertia 1.0000 | 1,955 (1,956), inertia 1.0179 | 🟢 4.6x |

**PCA**; the explained variance is relative to the CPU's. cuML 26.10 uses the covariance matrix:

| | CPU | kanok-gpu | cuML | GPU vs CPU |
|---|---|---|---|---|
| 5,000 x 1,000, 10 components (CPU: randomized) | 44 (49) | 29 (29), variance 1.0000 | 24 (25), variance 1.0000 | 🟢 1.5x |
| 20,000 x 4,096, 10 components (CPU: randomized) | 1,574 (1,587) | 311 (311), variance 1.0000 | 1,501 (1,504), variance 1.0000 | 🟢 5.1x |
| 20,000 x 4,096, 50 components (CPU: randomized) | 2,040 (2,047) | 363 (367), variance 1.0000 | 1,491 (1,496), variance 1.0002 | 🟢 5.6x |
| 100,000 x 1,024, 50 components (CPU: randomized) | 3,360 (3,366) | 399 (411), variance 1.0000 | 1,227 (1,231), variance 1.0003 | 🟢 8.4x |
| 1,000,000 x 128, 50 components (CPU: covariance_eigh) | 201 (206) | 525 (525), variance 0.9986 | 629 (630), variance 1.0000 | 🔴 0.4x |

**UMAP**; in brackets, how often the 10 nearest rows on the map give the right label. cuML also runs the
layout on the GPU:

| | CPU | kanok-gpu | cuML | GPU vs CPU |
|---|---|---|---|---|
| 5,000 x 50, 50 clusters | 407 (420) [1.000] | 415 (664) [1.000] | 168 (174) [1.000] | ⚪ 1.0x |
| 20,000 x 50, 50 clusters | 839 (847) [1.000] | 668 (669) [1.000] | 316 (331) [1.000] | 🟢 1.3x |
| MNIST, 70,000 x 784 | 8,459 (8,506) [0.969] | 6,229 (6,283) [0.968] | 2,091 (2,091) [0.970] | 🟢 1.4x |
| 200,000 x 50, 50 clusters | 12,749 (12,962) [0.993] | 9,300 (9,310) [1.000] | 4,256 (4,267) [1.000] | 🟢 1.4x |

**Matrix product**, float32:

| | CPU | kanok-gpu | CuPy | GPU vs CPU |
|---|---|---|---|---|
| (256 x 256) · (256 x 256) | 0.07 (1.23) | 0.27 (0.44) | 0.20 (0.25) | 🔴 0.3x |
| (1,024 x 1,024) · (1,024 x 1,024) | 3.38 (3.44) | 2.89 (2.96) | 2.21 (2.23) | ⚪ 1.2x |
| (4,096 x 4,096) · (4,096 x 4,096) | 209 (213) | 105 (105) | 37 (38) | 🟢 2.0x |
| (1,024 x 384) · (384 x 98,304) | 191 (199) | 206 (208) | 74 (75) | ⚪ 0.9x |

Without transfers, kanok-gpu's matrix product reaches 1,850 to 2,260 GFLOP/s (allocating and clearing the
result included), cuBLAS 7,400 to 8,000.

**First call** in a new process, which compiles the kernels:

| | First call | Later calls |
|---|---|---|
| gemm | 393 | 0.3 |
| search | 314 | 0.4 |
| kmeans | 1,021 | 18.9 |
| pca | 1,185 | 7.8 |
| umap | 385 | 56.8 |

</details>

<details>
<summary><b>🔭 Bayesian optimization</b></summary>

**Bayesian optimization**: lowest value found minus the true minimum (regret), over 20 seeds, with
scikit-optimize 0.10.2 and bayesian-optimization 3.4.0 at their defaults unless noted, 10 initial
points each. The time is for a whole run; the test functions themselves take microseconds.

| Function | Method | Median regret | 75% | Worst | Time per run |
|---|---|---|---|---|---|
| Branin (2-d, 35 calls) | kanok EI | 4.5e-05 | 1.3e-04 | 2.6e-04 | 0.06 s |
| | kanok EI, `noise=0` | 3.3e-05 | 9.6e-05 | 3.1e-04 | 0.06 s |
| | kanok LCB | 2.7e-04 | 7.4e-04 | 4.5e-03 | 0.06 s |
| | scikit-optimize (default `gp_hedge`) | 2.2e-03 | 1.1e-02 | 1.5e+00 | 4.8 s |
| | scikit-optimize EI | 5.5e-04 | 1.1e-03 | 4.6e-03 | 3.2 s |
| | bayesian-optimization | 2.6e-01 | 6.8e-01 | 1.2e+00 | 1.7 s |
| | random search | 1.1e+00 | 1.7e+00 | 3.6e+00 | |
| Hartmann-6 (6-d, 60 calls) | kanok EI | 8.2e-03 | 1.2e-01 | 8.9e-01 | 0.29 s |
| | kanok EI, `noise=0` | 5.5e-04 | 1.3e-01 | 1.9e+00 | 0.27 s |
| | kanok LCB | 6.1e-04 | 1.8e-01 | 1.7e+00 | 0.29 s |
| | scikit-optimize (default `gp_hedge`) | 6.1e-03 | 1.2e-01 | 1.3e+00 | 21 s |
| | scikit-optimize EI | 1.3e-01 | 1.5e-01 | 2.9e-01 | 11 s |
| | bayesian-optimization | 4.2e-02 | 1.4e-01 | 4.5e-01 | 8.3 s |
| | random search | 1.8e+00 | 1.9e+00 | 2.4e+00 | |

</details>

<details>
<summary><b>🗜️ Embedding compression</b></summary>

**Embedding compression**: 50,000 synthetic 1024-d embeddings (200 clusters in a 96-d subspace
plus noise, unit length) compressed to 256-d, then exact cosine top-10 for 1000 queries with
`CosineIndex`. Recall@10 is against the same search on the uncompressed vectors.

| Compression | Fit time | Recall@10 | 1000 cosine queries | Index size |
|---|---|---|---|---|
| none (1024-d) | - | 1.000 | 166.7 ms | 195 MiB |
| PCA (256-d) | 3,511 ms (scikit-learn: 2,595 ms) | 0.981 | 60.2 ms | 49 MiB |
| GaussianRandomProjection (256-d) | 46.1 ms | 0.544 | 59.3 ms | 49 MiB |
| SparseRandomProjection (256-d) | 43.9 ms | 0.544 | 58.5 ms | 49 MiB |

</details>

<details>
<summary><b>📝 Notes: how to read these numbers, and where kanok loses</b></summary>

Notes:

- **BM25 build** time is mostly copying 50,000 tokenized documents from Python lists into Rust.
- **One cosine query** is limited by memory bandwidth, so it ties with NumPy. Batches win because
  each block of stored vectors is read once per tile of up to 256 queries.
- **HNSW** uses clustered data (closer to real embeddings). On pure 128-d Gaussian noise, recall is
  much lower for kanok and hnswlib alike. kanok is still slower than hnswlib's hand-tuned C++
  on one thread; `add(parallel=True)` builds on all cores.
- **Linear models** fit `make_regression` / `make_classification` data. LinearRegression runs QR
  then an SVD of the small `R` factor (as LAPACK does); Ridge solves the `d × d` normal equations
  by Cholesky. The LogisticRegression coefficient difference (1e-4) is scikit-learn's L-BFGS
  stopping at its default `tol`; at tight tolerance the two agree to 1e-6. scikit-learn's
  LinearRegression time varies most between runs (270–450 ms here), so read that row as 1.4–2.2x.
- **Trees** search each node's split over all features in parallel when the node is large;
  scikit-learn's tree code is single-threaded. Forests grow whole trees in parallel, so the fair
  comparison is scikit-learn with `n_jobs=-1` (its default, `n_jobs=None`, uses one core).
  Gradient boosting stages are sequential in both; kanok's classifier takes 3.6 s on one thread
  (2.1x scikit-learn's speed) and 1.2 s with the parallel split search. Forest
  scores differ slightly because the random draws differ.
- **HistGradientBoosting** bins features into 255 buckets and is a different, faster algorithm
  (LightGBM-style); it is listed for perspective, not as a like-for-like comparison.
  `GradientBoostingClassifier` is the classic exact-split algorithm; kanok's histogram booster is
  `XGBClassifier`.
- **XGBoost** grows the same trees in both libraries, so the difference is in how the work is done.
  kanok evaluates 64 candidate splits at a time in vectorized code, moves rows to the children by
  row number over a per-feature copy of the bins, and predicts 16 rows at a time, testing the top
  five levels of a tree with AVX2 masks (QuickScorer) instead of following branches. On this hybrid
  CPU, xgboost fitted fastest with 6 threads (one per performance core) on all but the smallest
  data, and varied most with 16: its median fit was up to 7x its best there. The closest rows are the
  smallest data and 5 classes on all threads (1.3x to 1.4x). Held-out scores differ by up to 0.003
  because XGBoost's bins come from an approximate sketch.
- **LightGBM** grows the same trees in both libraries too. On one thread kanok fits 1.0x to 1.3x as
  fast and predicts at the same speed. On all threads it fits wide data and several classes faster
  (it grows a round's trees for each class side by side), and predicts 1.3x to 1.7x faster. It is
  slower on small data (15,000 rows: each split is tens of microseconds of work, and kanok's
  threads wake up for each, where lightgbm's OpenMP threads wait spinning) and on 750,000 rows,
  where gathering gradients and moving rows to the children are limited by memory.
- **KMeans** times include k-means++ seeding; the inertia ratio is kanok's over scikit-learn's
  (below 1 means kanok found a slightly better local minimum from its different random start).
  With k=100, seeding plus one iteration is about a quarter of kanok's time; the rest is Lloyd
  iterations.
- **PCA** rows are the best of 9 runs, alternating between the two libraries. `covariance_eigh`
  is the least stable: run separately instead of alternating, kanok measured 1.2x, so read it as
  0.7–1.2x. The randomized solver is approximate in both libraries (the spectrum decays slowly),
  so its row shows each one's largest component error against the exact solution for one seed.
  Over 20 seeds the median error is 7.5e-03 for both; the worst was 6e-02 (kanok) and 2e-02
  (scikit-learn).
- **SVM**: shrinking (on by default) pays off when fitting takes many steps: the linear SVC at
  10,000 rows took 31 s without it. With RBF at 10,000 rows it saves time on 16 threads (262 ms vs
  329 ms without) but costs time on one (596 ms vs 394 ms); pass `shrinking=False` there.
- **Gaussian process** fits start from the same point but may stop at different local maxima: at
  200 and 1,000 rows kanok's log likelihood is lower by 0.06 and 0.9, so those two fit rows don't
  compare equal results. In both, an irrelevant feature's length scale went to where the likelihood
  is flat, past scikit-learn's maximum. Over 640 other fits (15–200 rows, half noise-free, some
  features irrelevant), kanok's log likelihood was lower by more than 1e-3 in 14 (by 0.97 at most)
  and higher in 65. The benchmark pauses before each run: without it, OpenBLAS threads
  still spinning after scikit-learn's run made kanok's 200-row fit take 115 ms instead of 15 ms.
- **t-SNE**: Barnes–Hut takes `O(n log n)` per step; openTSNE switches to an FFT method from 10,000
  rows, which is why it wins on one thread at 70,000. Its 22 s at 10,000 rows don't depend on the
  thread count (measured with 4, 8 and 16).
- **UMAP**'s slow spot is the neighbor search: on all of MNIST, building and searching the HNSW
  index alone takes 6.4 s, and pynndescent's NN-descent 0.55 s. Cheaper index settings (as low as
  2.6 s) keep 0.98 to 0.996 recall on MNIST but only 0.82 to 0.96 on 50,000 x 50 clustered data, so
  the settings are unchanged. Seeded UMAP moves points on one thread in both libraries.
- **UMAP on tiny, separate clusters**: with 1,000 rows in 20 unconnected clusters, the parallel
  layout took as long as one thread (0.6 s; 0.2 s from a random start). The cause isn't known.
- **OpenMP waiting**: with the default policy, 16 threads on this machine made openTSNE take 5 s
  and umap-learn 1.4 s on digits, against 1.2 s and 0.3 s with `OMP_WAIT_POLICY=passive`, because
  waiting threads spin.
- **GPU**: it needs enough work to pay for the transfers. Cosine search gained with 100 queries at
  a time, but with one it lost below 1,000,000 rows and only matched the CPU there. The GPU's memory
  isn't what limits it: cuML takes 9.8 ms for one query on 1,000,000 rows and kanok-gpu 19 ms. Why
  hasn't been profiled. k-means lost at 10,000 x 32 and gained at 100,000 x 64; PCA's randomized solver
  gained from the smallest size tried, 5,000 x 1,000. PCA with at most 1,000 features and 10 times as
  many rows is faster on the CPU, whose covariance solver (`svd_solver="auto"`) takes 0.2 s for
  1,000,000 x 128.
- **UMAP on the GPU** gains little, for a different reason in each case. With 50 features, most of the
  time goes to the layout, which stays on the CPU. On MNIST (784 features), it goes to the neighbor
  search itself: in single runs, about 4.9 of 6.2 s. That search is exact, so it grows with the square
  of the number of rows, while the CPU's is approximate (HNSW).
- **cuML** is faster on most of these GPU tasks, often 1.3x to 3x. One measured difference is the matrix
  product, where cuBLAS computes about 3.6x faster; how much of each task that explains hasn't been
  profiled. kanok-gpu is faster on the larger PCAs, where it computes only the components asked for,
  and on the smallest searches.
- **Timing next to other libraries**: threads that they leave spinning slowed kanok on the CPU by up to
  4x when the libraries took turns, so in the GPU benchmark it's timed on its own, before and after
  them.
- **Bayesian optimization** gets stuck in a local minimum for some seeds on Hartmann-6: kanok's
  worst seed is worse than scikit-optimize EI's or bayesian-optimization's, although its median is
  better. Two functions are a small sample; noisy or higher-dimensional problems may differ.
- **Embedding compression** shows the size–recall trade-off on data built to have low-dimensional
  structure, which favors PCA: it keeps 98% of the top-10 neighbors at a quarter of the size, with
  2.8x faster search. Random projections fit in under 50 ms but keep 54% at 256-d (65% at 512-d).
  kanok's PCA fit is slower than scikit-learn's on this float32 data because kanok computes in
  float64: given float64 input, scikit-learn takes 4.2 s and kanok 3.4 s (best of 4).

</details>

<a id="development"></a>

## 🛠️ Development

```bash
uv venv && source .venv/bin/activate
uv pip install maturin numpy pytest bm25s rank-bm25 scikit-learn   # umap-learn, xgboost, lightgbm for their tests
maturin develop --release -m crates/python/Cargo.toml
pytest crates/python/tests
cargo test --workspace
```

The documentation is in `docs`, with API pages generated from the docstrings. With kanok installed:

```bash
uv pip install -r docs/requirements.txt && uv pip install --no-deps kanok-gpu
sphinx-build -W docs docs/_build/html
```

If maturin complains that both `VIRTUAL_ENV` and `CONDA_PREFIX` are set, run `unset CONDA_PREFIX`.

Layout: `crates/core` is the pure-Rust library (`kanok-core`), `crates/python` the PyO3 bindings
(`kanok` on PyPI). `crates/gpu` (`kanok-gpu`) and `crates/gpu-python` (its bindings) are a workspace of
their own, as they need CUDA headers to build; see
[`crates/gpu/README.md`](https://github.com/kfuangsung/kanok/blob/main/crates/gpu/README.md).

See [CONTRIBUTING.md](https://github.com/kfuangsung/kanok/blob/main/CONTRIBUTING.md) for the checks
CI runs and what a change needs, and
[SECURITY.md](https://github.com/kfuangsung/kanok/blob/main/SECURITY.md) to report a vulnerability.

<a id="license"></a>

## 📄 License

MIT OR Apache-2.0.
