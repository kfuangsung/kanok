# 🔥 kanok-core

[![crates.io](https://img.shields.io/crates/v/kanok-core?color=ea580c&logo=rust)](https://crates.io/crates/kanok-core)
[![docs.rs](https://img.shields.io/docsrs/kanok-core?logo=docsdotrs)](https://docs.rs/kanok-core)
![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-b7410e?logo=rust)

Retrieval and classic ML algorithms, written from scratch in 🦀 Rust:

- 🔎 **Retrieval:** BM25 (Lucene IDF), exact top-k cosine search (rayon + GEMM tiles), HNSW
- 📈 **Linear models** with scikit-learn's objectives: least squares, Ridge, Lasso, logistic
  regression (faer for the linear algebra)
- 🌳 **Trees**, scikit-learn's algorithms: CART decision trees, random forests, gradient boosting
  (rayon-parallel); XGBoost's histogram algorithm, with the same trees, faster than xgboost; and
  LightGBM's leaf-wise boosting, with the same trees as lightgbm, categorical features and GOSS
- 🧭 **Support vector machines:** classification and regression
- 🎯 **Gaussian process regression** and **Bayesian optimization**
- 🧩 **Unsupervised:** k-means, PCA, random projections
- 🗺️ **Maps:** t-SNE (Barnes–Hut, exact) and UMAP

```bash
cargo add kanok-core   # Rust 1.88+
```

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
let model = Lasso::new().alpha(0.1).fit(x.view(), y.view())?;
let clf = LogisticRegression::new().c(1.0).fit(x.view(), labels01.view())?;

use kanok_core::ensemble::GradientBoostingRegressor;
let gb = GradientBoostingRegressor::new().learning_rate(0.1).fit(x32.view(), y.view())?; // f32 X
let y_hat = gb.predict(x32_test.view())?;

use kanok_core::xgboost::XgbRegressor;
let xgb = XgbRegressor::new().max_depth(6).fit(x32.view(), y.view())?;  // NaN = missing
let y_hat = xgb.predict(x32_test.view())?;   // (n, 1)

use kanok_core::lightgbm::LgbmRegressor;
let lgbm = LgbmRegressor::new().num_leaves(31).categorical_feature(vec![3])
    .fit(x32.view(), y.view())?;                 // grown leaf by leaf, as LightGBM does

use kanok_core::manifold::Umap;
let map = Umap::new().fit(x.view())?.embedding;   // (n, 2)

use kanok_core::bayes_opt::{BayesOpt, Dimension};
let mut opt = BayesOpt::new(vec![Dimension::log_uniform(1e-5, 1e-1)]);
let x = opt.ask()?;
opt.tell(&x, train_and_validate(&x))?;
```

🐍 Python bindings: `pip install kanok`. 📊 Benchmarks and details:
<https://github.com/kfuangsung/kanok>.

License: MIT OR Apache-2.0.
