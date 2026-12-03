# ⚡ kanok-gpu

CUDA versions of [kanok](https://github.com/kfuangsung/kanok)'s algorithms, with kernels written
in 🦀 Rust ([cuTile](https://github.com/NVIDIA/cuda-rust)). Under construction.

## Building

Needs Rust 1.89+, Linux x86_64, and CUDA 13.0+ headers and libclang, which pip provides:

```bash
uv pip install maturin nvidia-cuda-runtime nvidia-cuda-crt nvidia-cuda-tileiras nvidia-curand libclang
source crates/gpu/env.sh      # in the environment with those packages
cargo test --release --manifest-path crates/gpu/Cargo.toml
maturin develop --release -m crates/gpu-python/Cargo.toml && pytest crates/gpu-python/tests
```

Tests that need a GPU are skipped without one; `KANOK_GPU_REQUIRED=1` makes that an error.

License: MIT OR Apache-2.0.
