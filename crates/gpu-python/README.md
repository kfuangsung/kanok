# ⚡ kanok-gpu

CUDA versions of [kanok](https://github.com/kfuangsung/kanok)'s algorithms, with kernels written
in 🦀 Rust ([cuTile](https://github.com/NVIDIA/cuda-rust)). Linux x86_64, an NVIDIA GPU from
Ampere on, and a driver for CUDA 13.

```bash
pip install kanok kanok-gpu     # about 540 MB with NVIDIA's kernel compiler
```

```python
import kanok

index = kanok.CosineIndex(embeddings, device="cuda")   # same results as on the CPU
ids, sims = index.search(queries, 10)
```

The first call of each kernel compiles it, which takes 0.2 to 1.5 seconds.

License: MIT OR Apache-2.0.
