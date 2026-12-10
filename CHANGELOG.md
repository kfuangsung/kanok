# Changelog

Notable changes to kanok. `kanok` (PyPI), `kanok-core` (crates.io) and `kanok-gpu` share one version
number. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). While the version
is 0.x, a minor release may change the API; such changes are listed under "Changed".

## [Unreleased]

## [0.9.0] - 2026-12-10

### Added

- `LGBMRegressor` and `LGBMClassifier` (`kanok_core::lightgbm`): LightGBM's CPU `gbdt`, with its
  parameter names and defaults. On the same data they grow the same trees as lightgbm 4.7 running on
  one thread, node by node. They support NaN as missing, sample weights, bagging, `colsample_bytree`
  and early stopping. Columns listed in `categorical_feature` are split by category, as LightGBM
  does, and `data_sample_strategy="goss"` (or `boosting_type="goss"`) turns on GOSS.
- `CONTRIBUTING.md`, `SECURITY.md` and this changelog.
- Releases wait for the maintainer's approval before publishing, and the workflows' actions are
  pinned to commit SHAs.

## [0.8.0] - 2026-12-04

### Added

- `XGBRegressor` and `XGBClassifier` (`kanok_core::xgboost`): XGBoost's CPU `hist` algorithm, with
  its parameter names and defaults. They grow the same trees as xgboost 3.4 wherever both libraries
  cut the features into the same bins. They support NaN as missing, sample weights, row and feature
  sampling, and early stopping. On the benchmark they fit 1.3x to 3.1x faster than xgboost.
- A documentation site: <https://kfuangsung.github.io/kanok/>.

## [0.7.0] - 2026-12-03

### Added

- `kanok-gpu`, an optional CUDA package (Python and Rust) built on cuTile. `device="cuda"` is
  accepted by `CosineIndex`, `KMeans`, `PCA` (randomized solver) and `UMAP` (neighbor search). GPU
  results agree with the CPU's: rows that rounding could affect are computed again on the CPU.

### Changed

- `KMeans` and `PCA` run faster on the CPU: centering, finiteness checks and inertia are computed in
  parallel, and the tall SVD goes through a QR decomposition.

## [0.6.0] - 2026-12-03

### Added

- `TSNE` (Barnes–Hut and exact), checked against scikit-learn.
- `UMAP`, with umap-learn's parameters and defaults.
- `HNSW(metric="euclidean")` (the default is still cosine), and `HNSW.add(parallel=True)`, a
  parallel build whose graph doesn't depend on the number of threads.

## [0.5.0] - 2026-12-03

### Added

- `GaussianProcessRegressor`, with scikit-learn's kernels and hyperparameter fitting.
- `BayesianOptimizer`.

## [0.4.0] - 2026-12-02

### Added

- `SVC` and `SVR`, with linear, RBF, polynomial and sigmoid kernels.

## [0.3.0] - 2026-12-02

### Added

- `KMeans`, `PCA`, `GaussianRandomProjection` and `SparseRandomProjection`, matching scikit-learn.

## [0.2.0] - 2026-12-02

### Added

- `DecisionTreeClassifier` and `DecisionTreeRegressor` (CART, matching scikit-learn node by node).
- `RandomForestClassifier` and `RandomForestRegressor`.
- `GradientBoostingClassifier` and `GradientBoostingRegressor`.

## [0.1.0] - 2026-12-02

### Added

- `BM25` keyword search, `CosineIndex` (exact cosine top-k) and `HNSW` (approximate nearest
  neighbors).
- `LinearRegression`, `Ridge`, `Lasso` and `LogisticRegression`.

[Unreleased]: https://github.com/kfuangsung/kanok/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/kfuangsung/kanok/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/kfuangsung/kanok/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/kfuangsung/kanok/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/kfuangsung/kanok/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/kfuangsung/kanok/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/kfuangsung/kanok/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/kfuangsung/kanok/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/kfuangsung/kanok/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/kfuangsung/kanok/releases/tag/v0.1.0
