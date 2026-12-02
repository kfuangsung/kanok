# kanok

> **Lai Kanok (ลายกนก)** is the flame-like pattern at the root of Thai ornamental art.
> Machine learning is about finding patterns in data.

Fast retrieval and classic ML algorithms, written from scratch in Rust, with Python bindings.

**Status:** Phase A (retrieval) is done: BM25 keyword search, exact top-k cosine search and an
HNSW approximate nearest-neighbor index. Phase B (classic ML) has linear models (least squares,
Ridge, Lasso, logistic regression), tree models (decision trees, random forests, gradient
boosting), support vector machines, and unsupervised models (k-means, PCA, random projections).
Bayesian optimization, UMAP and GPU versions come later.

| Package | What it is |
|---|---|
| `kanok` | Python package (PyO3 bindings) |
| `kanok-core` | Rust library crate |

## Installation

**Python** (3.10+; prebuilt wheels for Linux x86_64/aarch64, macOS arm64/x86_64 and Windows x64):

```bash
pip install kanok        # or: uv pip install kanok
```

NumPy is the only dependency. On other platforms pip builds from source, which needs a Rust
toolchain (1.88+, via [rustup](https://rustup.rs)).

**Rust** (1.88+):

```bash
cargo add kanok-core
```

To build from a clone instead, see [Development](#development).

## Python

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

# HNSW approximate nearest neighbors (cosine)
hnsw = kanok.HNSW(dim=384, m=16, ef_construction=200, seed=42)
hnsw.add(emb)
idx, sims = hnsw.search(emb[:100], 10, ef=64)  # higher ef: better recall, slower
```

Heavy work releases the GIL. Inputs are cast to `float32`; results are `int64` indices and
scores sorted best first. Wrong dimensions or parameters raise `ValueError`.

### Linear models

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

### Trees and ensembles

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

### Support vector machines

scikit-learn's `SVC` and `SVR`: linear, RBF, polynomial and sigmoid kernels, any number of
classes (one-vs-one), `sample_weight` and `class_weight`. Scale the features first.

```python
from kanok import SVC, SVR

clf = SVC(C=1.0, kernel="rbf", gamma="scale").fit(X, labels)
clf.predict(X_test); clf.decision_function(X_test)
clf.support_vectors_, clf.dual_coef_, clf.intercept_

SVR(kernel="rbf", C=10.0, epsilon=0.1).fit(X, y).predict(X_test)
```

Differences from scikit-learn: kernel values are `float64` (libsvm uses `float32`);
`support_` always indexes the `X` you passed (with zero sample weights, scikit-learn's counts only
the other rows); a kernel value that overflows is an error. Not supported: `probability`,
precomputed or callable kernels, sparse input.

### Clustering and dimensionality reduction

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

## Rust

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

use kanok_core::cluster::KMeans;
use kanok_core::decomposition::{NComponents, Pca};

let km = KMeans::new(8).random_state(0).fit(x.view())?;   // km.labels, km.centers
let pca = Pca::new(NComponents::Count(50)).fit(x.view())?;
let z = pca.transform(x.view())?;

use kanok_core::svm::{Kernel, Svc, Svr};

let svc = Svc::new().kernel(Kernel::Rbf { gamma: 0.1 }).fit(x.view(), classes.view())?;
let svr = Svr::new().kernel(Kernel::Linear).epsilon(0.1).fit(x.view(), y.view())?;
```

## How results are checked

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
| SVC, SVR | the optimality conditions in float64, at `tol=1e-9` | feasible; KKT violation below 2e-9 (SVR residuals within 5e-9); relative duality gap below 1e-8 (not for sigmoid, which isn't positive semidefinite); SVC's dual objective at least as good as scikit-learn's |
| SVC, SVR | scikit-learn (4 kernels, weights; SVC: 2 and 3 classes) | decision values and predictions within 1e-4 (1e-3 linear); libsvm's `float32` kernel limits the comparison |
| KMeans | scikit-learn, same starting centers (incl. weights, an empty cluster) | same labels and `n_iter_`, centers within 1e-10 (observed ~1e-15); k-means++ / random: best of 10 within 1% inertia |
| PCA | scikit-learn's same solver (`full`, `covariance_eigh`), tall / wide / square | same signs; components within 1e-8 (observed ~1e-15), variances within 1e-8; `randomized` within 1e-6 of the exact answer on a decaying spectrum |
| Random projections | scikit-learn | same Johnson–Lindenstrauss size; entry distributions and density; >99% of distances within (1 ± ε) |

`rank_bm25.BM25Okapi` uses a different IDF (with an epsilon floor), so it appears only in the
speed benchmark.

Tree tests have one known source of difference: when two splits of a node are exactly as good,
scikit-learn keeps the first in a random feature order and kanok the lowest feature index. Ties
are common in small nodes, so the tests compare the trees node by node and require any differing
split to be a genuine tie; the exact tests use settings without ties.

## Benchmarks

Intel i5-13400F (10 cores, 16 threads), Linux, NumPy 2.5 (OpenBLAS), scikit-learn 1.9. Best of
7 runs (3 for builds and fits); numbers move by about ±20% between runs.
Reproduce with `python crates/python/bench/bench_vs_python.py`; Rust-only numbers with
`cargo bench -p kanok-core`.

| Task | Baseline | kanok | Speed-up |
|---|---|---|---|
| BM25, 50,000 docs: build | rank_bm25: 590.1 ms | 378.0 ms | 1.6x |
| BM25, 50,000 docs: top-10 for 100 queries | rank_bm25: 2,779.0 ms | 1.8 ms | 1,528x |
| BM25, 50,000 docs: top-10 for 100 queries | bm25s: 25.4 ms | 1.8 ms | 14.0x |
| Cosine top-10, 100,000 x 384: 1 query | NumPy: 2.5 ms | 2.4 ms | 1.1x |
| Cosine top-10, 100,000 x 384: 100 queries | NumPy: 54.2 ms | 16.8 ms | 3.2x |
| HNSW ef=16 (recall@10 0.995), 50,000 x 128 clustered, 1000 queries | kanok exact: 41.4 ms | 2.7 ms | 15.1x |
| HNSW ef=64 (recall@10 1.000), 50,000 x 128 clustered, 1000 queries | kanok exact: 41.4 ms | 6.5 ms | 6.4x |
| HNSW build, 50,000 x 128 (1 thread) | hnswlib: 6,073.8 ms | 9,107.2 ms | 0.7x |
| HNSW ef=16, 1000 queries (hnswlib recall@10 0.978) | hnswlib: 2.0 ms | 2.8 ms | 0.7x |
| HNSW ef=64, 1000 queries (hnswlib recall@10 1.000) | hnswlib: 3.9 ms | 5.4 ms | 0.7x |
| LinearRegression fit, 100,000 x 100 (max coef diff 2.8e-13) | scikit-learn: 446.2 ms | 207.5 ms | 2.2x |
| Ridge fit, 100,000 x 100 (max coef diff 1.6e-12) | scikit-learn: 58.4 ms | 41.3 ms | 1.4x |
| Lasso alpha=1 fit, 100,000 x 100 (max coef diff 1.4e-14) | scikit-learn: 54.7 ms | 51.5 ms | 1.1x |
| LogisticRegression fit, 100,000 x 100 (max coef diff 1.0e-04) | scikit-learn: 673.2 ms | 311.1 ms | 2.2x |
| DecisionTreeRegressor fit, 100,000 x 20 (R² 0.795 vs 0.792) | scikit-learn: 1,190.8 ms | 609.4 ms | 2.0x |
| DecisionTreeClassifier fit, 100,000 x 20 (accuracy 0.922 vs 0.925) | scikit-learn: 1,620.9 ms | 474.6 ms | 3.4x |
| RandomForestRegressor(100) fit, 20,000 x 20 (R² 0.886 vs 0.884) | scikit-learn n_jobs=-1: 1,185.8 ms | 776.4 ms | 1.5x |
| RandomForestRegressor(100) fit, 20,000 x 20 (R² 0.886 vs 0.884) | scikit-learn n_jobs=1: 10.6 s | 768.9 ms | 13.8x |
| RandomForestClassifier(100) fit, 20,000 x 20 (accuracy 0.957 vs 0.960) | scikit-learn n_jobs=-1: 343.6 ms | 169.6 ms | 2.0x |
| RandomForestClassifier(100) fit, 20,000 x 20 (accuracy 0.957 vs 0.960) | scikit-learn n_jobs=1: 2,985.2 ms | 166.9 ms | 17.9x |
| GradientBoostingRegressor(100) fit, 20,000 x 20 (R² 0.946 vs 0.946) | scikit-learn: 5,392.7 ms | 911.9 ms | 5.9x |
| GradientBoostingClassifier(100) fit, 20,000 x 20 (accuracy 0.930 vs 0.930) | scikit-learn: 5,461.2 ms | 943.9 ms | 5.8x |
| GradientBoostingClassifier(100) fit, 20,000 x 20 (accuracy 0.930 vs 0.959) | HistGradientBoosting (different algorithm): 240.8 ms | 960.4 ms | 0.3x |
| KMeans k=8 fit, 100,000 x 50 (inertia ratio 0.980) | scikit-learn: 163.7 ms | 59.0 ms | 2.8x |
| KMeans k=100 fit, 100,000 x 50 (inertia ratio 1.000) | scikit-learn: 1,215.7 ms | 1,007.2 ms | 1.2x |
| PCA covariance_eigh fit, 100,000 x 200, 20 components (max component diff 1e-14) | scikit-learn: 48 ms | 69 ms | 0.7x |
| PCA full fit, 100,000 x 200, 20 components (max component diff 3e-14) | scikit-learn: 774 ms | 510 ms | 1.5x |
| PCA randomized fit, 100,000 x 200, 20 components (max component error 7e-03 vs 4e-03) | scikit-learn: 891 ms | 418 ms | 2.1x |
| GaussianRandomProjection fit + transform, 10,000 x 1024 -> 256 | scikit-learn: 30.8 ms | 24.7 ms | 1.2x |
| SparseRandomProjection fit + transform, 10,000 x 1024 -> 256 | scikit-learn: 157.4 ms | 12.7 ms | 12.4x |

**Support vector machines** on 20 features. libsvm is single-threaded, so kanok's times are given
for 16 threads and for one. Minimum of 3–5 runs alternating between the libraries (medians are
within 5%); the speed-up is scikit-learn's time over kanok's.

| Task | scikit-learn | kanok, 16 threads | kanok, 1 thread |
|---|---|---|---|
| SVC rbf fit, 2,000 rows | 28 ms | 25 ms (1.1x) | 35 ms (0.8x) |
| SVC rbf fit, 10,000 rows | 390 ms | 266 ms (1.5x) | 602 ms (0.6x) |
| SVC rbf fit, 20,000 rows | 1,479 ms | 825 ms (1.8x) | 2,334 ms (0.6x) |
| SVC linear fit, 2,000 rows | 174 ms | 200 ms (0.9x) | 239 ms (0.7x) |
| SVC linear fit, 10,000 rows | 6,656 ms | 7,257 ms (0.9x) | 7,845 ms (0.9x) |
| SVR rbf fit, 2,000 rows | 74 ms | 65 ms (1.1x) | 109 ms (0.7x) |
| SVR rbf fit, 10,000 rows | 1,921 ms | 1,383 ms (1.4x) | 2,715 ms (0.7x) |
| SVC rbf predict, 10,000 rows | 544 ms | 26 ms (21x) | 176 ms (3.1x) |
| SVC linear predict, 10,000 rows | 616 ms | 47 ms (13x) | 314 ms (2.0x) |
| SVR rbf predict, 10,000 rows | 2,500 ms | 115 ms (22x) | 788 ms (3.2x) |

**Embedding compression**: 50,000 synthetic 1024-d embeddings (200 clusters in a 96-d subspace
plus noise, unit length) compressed to 256-d, then exact cosine top-10 for 1000 queries with
`CosineIndex`. Recall@10 is against the same search on the uncompressed vectors.

| Compression | Fit time | Recall@10 | 1000 cosine queries | Index size |
|---|---|---|---|---|
| none (1024-d) | - | 1.000 | 166.7 ms | 195 MiB |
| PCA (256-d) | 3,511 ms (scikit-learn: 2,595 ms) | 0.981 | 60.2 ms | 49 MiB |
| GaussianRandomProjection (256-d) | 46.1 ms | 0.544 | 59.3 ms | 49 MiB |
| SparseRandomProjection (256-d) | 43.9 ms | 0.544 | 58.5 ms | 49 MiB |

Notes:

- **BM25 build** time is mostly copying 50,000 tokenized documents from Python lists into Rust.
- **One cosine query** is limited by memory bandwidth, so it ties with NumPy. Batches win because
  each block of stored vectors is read once per tile of up to 256 queries.
- **HNSW** uses clustered data (closer to real embeddings). On pure 128-d Gaussian noise, recall is
  much lower for kanok and hnswlib alike. kanok is still slower than hnswlib's hand-tuned C++;
  parallel build and a flatter link layout are the next steps.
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
  (LightGBM-style); it is listed for perspective, not as a like-for-like comparison. kanok
  implements the classic exact-split algorithm (`GradientBoostingClassifier`).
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
- **Embedding compression** shows the size–recall trade-off on data built to have low-dimensional
  structure, which favors PCA: it keeps 98% of the top-10 neighbors at a quarter of the size, with
  2.8x faster search. Random projections fit in under 50 ms but keep 54% at 256-d (65% at 512-d).
  kanok's PCA fit is slower than scikit-learn's on this float32 data because kanok computes in
  float64: given float64 input, scikit-learn takes 4.2 s and kanok 3.4 s (best of 4).

## Development

```bash
uv venv && source .venv/bin/activate
uv pip install maturin numpy pytest bm25s rank-bm25 scikit-learn
maturin develop --release -m crates/python/Cargo.toml
pytest crates/python/tests
cargo test --workspace
```

If maturin complains that both `VIRTUAL_ENV` and `CONDA_PREFIX` are set, run `unset CONDA_PREFIX`.

Layout: `crates/core` is the pure-Rust library (`kanok-core`), `crates/python` the PyO3 bindings
(`kanok` on PyPI).

## License

MIT OR Apache-2.0.
