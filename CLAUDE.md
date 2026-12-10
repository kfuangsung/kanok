# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

kanok: retrieval and classic ML algorithms written from scratch in Rust, with Python bindings that follow
scikit-learn's API, and an optional CUDA package. Rust and Python packages share one version.

## Commands

Setup (the tests compare against reference libraries):

```bash
uv venv && source .venv/bin/activate
unset CONDA_PREFIX      # maturin refuses to run when VIRTUAL_ENV and CONDA_PREFIX are both set
uv pip install maturin numpy pytest bm25s rank-bm25 scikit-learn    # umap-learn, xgboost, lightgbm for their tests
```

Everything CI checks for the main workspace, in order:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo +1.88 check -p kanok-core --lib                       # MSRV
maturin develop --release -m crates/python/Cargo.toml       # again after every Rust change
pytest crates/python/tests
```

Parts of it, and benchmarks:

```bash
cargo test -p kanok-core --release retrieval::hnsw          # tests whose path contains this
pytest crates/python/tests/test_cluster.py -k same_start_same_result
cargo bench -p kanok-core --bench retrieval
python crates/python/bench/bench_vs_python.py --quick --only bm25   # against the Python libraries
```

Documentation (Sphinx, published from `main` to https://kfuangsung.github.io/kanok/):

```bash
uv pip install -r docs/requirements.txt && uv pip install --no-deps kanok-gpu
sphinx-build -W docs docs/_build/html
```

GPU crates (separate workspace, Rust 1.89+, Linux). `env.sh` finds the CUDA headers, libclang and
`tileiras` in the active environment's pip packages:

```bash
uv pip install nvidia-cuda-runtime nvidia-cuda-crt nvidia-cuda-tileiras nvidia-curand libclang
source crates/gpu/env.sh
(cd crates/gpu && cargo clippy --workspace --all-targets --locked -- -D warnings)
KANOK_GPU_REQUIRED=1 cargo test --release --manifest-path crates/gpu/Cargo.toml
maturin develop --release -m crates/gpu-python/Cargo.toml
KANOK_GPU_REQUIRED=1 pytest crates/gpu-python/tests
```

CI has no GPU: GPU tests are skipped there, so run them locally after touching the GPU crates or the
core code they use. `KANOK_GPU_REQUIRED=1` turns a skip into an error.

## Architecture

Two workspaces, so that nothing in the main one needs CUDA:

- Root: `crates/core` (`kanok-core`, pure Rust) and `crates/python` (the `kanok` wheel).
- `crates/gpu` (`kanok-gpu`) with `crates/gpu-python` (the `kanok-gpu` wheel), and their own
  `Cargo.lock`. cuTile's versions are pinned exactly because it is an early-stage project.

**Layers of one algorithm.** `crates/core/src/<area>.rs` holds the algorithm on `ndarray` views
(builder-style parameters, `KanokError`). `crates/python/src/<area>.rs` is a thin PyO3 layer that
converts arrays and releases the GIL. `crates/python/python/kanok/<area>.py` is the public estimator,
which checks inputs, resolves scikit-learn's options and sets the fitted attributes. `BM25` and `HNSW`
are exported straight from the compiled module `kanok._kanok`; its types are in `_kanok.pyi`, which is
written by hand. `_base.py` has the estimator plumbing that makes `clone`, pipelines and `GridSearchCV`
work without depending on scikit-learn.

**The reference library defines what is correct.** Tests compare with scikit-learn, xgboost, umap-learn, bm25s or
NumPy at stated tolerances, and the README's "How results are checked" table lists them. Known
differences are documented rather than hidden. Trees cast features to `float32`, as scikit-learn does;
most other estimators use `float64`, and vector search `float32`.

**Approximate, then exact.** Fast paths (matrix products, `float32`, the GPU) only preselect; rows that
rounding could affect are computed again exactly. See `neighbors.rs`, and `best_in` in
`retrieval/exact.rs`, which the GPU index uses for its final scores.

**GPU.** `device="cuda"` in Python imports `kanok_gpu` on demand (`_check_device` in `_base.py`).
k-means and PCA keep their logic in core and take the heavy steps through a `Device` trait
(`cluster/offload.rs`, `decomposition/offload.rs`) that `crates/gpu` implements. UMAP takes neighbors
computed elsewhere (`Umap::fit_with_neighbors`). `FlatIndex` (`crates/gpu/src/index.rs`) gets the best
score per block of rows from the GPU and rescores candidate blocks on the CPU. The concepts are
explained in `crates/gpu/README.md`.

**Randomness** comes from `rng.rs`, seeded by `random_state`, so results agree with scikit-learn
statistically, not draw by draw.

## Conventions

- Docstrings are Google style and become the API pages, so a list such as "Other arguments: ..." inside
  `Args:` would be shown as a parameter. `crates/python/tests/test_docs.py` fails if a public name isn't
  listed in `docs/api/index.md`, a public member has no docstring, or an example in `docs/guide` or
  `docs/index.md` doesn't run.
- `README.md` is also PyPI's page: no GitHub-only syntax, absolute image URLs, explicit `<a id>` anchors.
  Headings have emojis, and benchmark tables use 🟢/⚪/🔴 and keep the rows where kanok is slower.
- Benchmarks: let no other library's threads spin while kanok is timed, report quality next to time, and
  include transfers in GPU timings.

## Pull requests and releases

- Every change goes through a PR. Before merging, read every job's own conclusion
  (`gh run view <id> --json headSha,jobs`) and compare `headSha` with `HEAD`: "CI OK" has reported
  success with a macOS job that never got a runner. `docs.yml` is not part of "CI OK".
- A user-visible change adds a line under "Unreleased" in `CHANGELOG.md`; a release turns that
  heading into the version and date, and adds the compare link at the bottom.
- A release bumps the version in the root `Cargo.toml`, `crates/gpu/Cargo.toml` and
  `crates/gpu-python/Cargo.toml`, the `kanok-core` dependency in `crates/python`, `crates/gpu` and
  `crates/gpu-python`, the `kanok>=` range in `crates/gpu-python/pyproject.toml`, and both `Cargo.lock`
  files. Running `release.yml` by hand only builds; pushing a `vX.Y.Z` tag publishes to PyPI, crates.io
  and GitHub. Tag only after `main`'s own CI run is green, and test the built GPU wheel on a machine
  with a GPU first.
