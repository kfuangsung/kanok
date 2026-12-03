# 🚀 Installation

```bash
pip install kanok        # or: uv pip install kanok
```

Python 3.10 or newer. Prebuilt wheels cover Linux (x86_64, aarch64), macOS (arm64, x86_64) and
Windows (x64). On other platforms pip builds from source, which needs a Rust toolchain
(1.88+, via [rustup](https://rustup.rs)).

## GPU

```bash
pip install kanok kanok-gpu     # about 540 MB with NVIDIA's kernel compiler
```

Optional: Linux x86_64, an NVIDIA GPU from Ampere on, and a driver for CUDA 13. See
[On the GPU](guide/gpu.md).

## Threads

kanok uses all CPU cores and releases the GIL during heavy work. Set `RAYON_NUM_THREADS` before
starting Python to use fewer.
