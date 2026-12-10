# Contributing to kanok

Thanks for your interest! Bug reports, questions, and pull requests are all welcome.

## Reporting a bug

Open an issue that includes:

- the kanok version (`python -c "import kanok; print(kanok.__version__)"`), your OS and your Python
  version;
- a short script that shows the problem, ideally with a small random dataset;
- what you expected, and if a reference library (scikit-learn, xgboost, lightgbm, umap-learn, bm25s)
  gives a different result, what that library returns.

Security issues go through [SECURITY.md](SECURITY.md), not public issues.

## Setting up

You need Rust 1.88 or newer, Python 3.10 or newer, and [uv](https://docs.astral.sh/uv/).

```bash
uv venv && source .venv/bin/activate
unset CONDA_PREFIX      # maturin refuses to run when VIRTUAL_ENV and CONDA_PREFIX are both set
uv pip install maturin numpy pytest bm25s rank-bm25 scikit-learn   # umap-learn, xgboost, lightgbm for their tests
maturin develop --release -m crates/python/Cargo.toml              # again after every Rust change
```

## Checks

CI runs these, so run them before opening a pull request:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo +1.88 check -p kanok-core --lib       # minimum supported Rust version
pytest crates/python/tests
```

To run only part of the suite: `cargo test -p kanok-core --release retrieval::hnsw` or
`pytest crates/python/tests/test_cluster.py -k same_start_same_result`.

If you change the documentation, build it as well:

```bash
uv pip install -r docs/requirements.txt && uv pip install --no-deps kanok-gpu
sphinx-build -W docs docs/_build/html
```

The GPU crates (`crates/gpu`, `crates/gpu-python`) are a separate workspace that needs CUDA. To set
them up, see [`crates/gpu/README.md`](crates/gpu/README.md) and the GPU section of
[CLAUDE.md](CLAUDE.md). CI has no GPU, so if you change those crates, or the core code they use, run
the GPU tests yourself with `KANOK_GPU_REQUIRED=1`.

## How the code is organized

Each algorithm has three layers:

1. `crates/core/src/<area>.rs`: the algorithm itself, in pure Rust on `ndarray` views.
2. `crates/python/src/<area>.rs`: a thin PyO3 layer that converts the arrays and releases the GIL.
3. `crates/python/python/kanok/<area>.py`: the public estimator. It checks the inputs and follows
   scikit-learn's API.

[CLAUDE.md](CLAUDE.md) explains the architecture in more detail.

## What a change needs

- **Tests against the reference library.** Correctness means agreeing with scikit-learn, xgboost,
  lightgbm, umap-learn, bm25s or NumPy at a stated tolerance. New behavior needs a test that compares
  against one of them. A known difference is documented in the README's "How results are checked"
  section, not hidden by loosening a tolerance.
- **Docstrings in Google style.** They become the API pages. Every public name has to be listed in
  `docs/api/index.md`, and the examples in `docs/guide` must run. `test_docs.py` checks both.
- **A README that still works on PyPI.** The README is also PyPI's page, so use absolute URLs for
  images and links to other files, and no GitHub-only syntax.
- **Honest benchmarks.** Report quality next to time. Don't let another library's threads spin while
  kanok is being timed. Keep the rows where kanok is slower (🔴).

## Pull requests

- Branch from `main` and keep each pull request focused on one change.
- Describe what changed and why. For speed work, include benchmark numbers from before and after.
- If users would notice the change, add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).
- Every CI job must pass before a merge.
- By contributing, you agree that your work is licensed under kanok's dual MIT OR Apache-2.0
  license.
