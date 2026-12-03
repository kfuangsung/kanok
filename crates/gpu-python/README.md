# ⚡ kanok-gpu

CUDA versions of [kanok](https://github.com/kfuangsung/kanok)'s algorithms, with kernels written
in 🦀 Rust ([cuTile](https://github.com/NVIDIA/cuda-rust)).

```bash
pip install kanok kanok-gpu     # about 540 MB with NVIDIA's kernel compiler
```

Linux x86_64, an NVIDIA GPU from Ampere on (tested on an RTX 3060), and a driver for CUDA 13.

```python
import kanok

index = kanok.CosineIndex(embeddings, device="cuda")
ids, sims = index.search(queries, 10)

kanok.KMeans(100, device="cuda").fit(X)
kanok.PCA(50, device="cuda").fit(X)               # the randomized solver
kanok.UMAP(device="cuda").fit_transform(X)        # exact neighbors from the GPU
```

Also directly: `kanok_gpu.FlatIndex` (cosine or Euclidean search), `kanok_gpu.knn`,
`kanok_gpu.gemm` and `kanok_gpu.is_available()`.

| | Task | Speed-up over kanok on 16 CPU threads |
|---|---|---|
| 🔎 | Cosine top-10, 1,000,000 x 384, 1,024 queries | 🟢 4.2x |
| 🔎 | Cosine top-10, 10,000 x 384, 1 query | 🔴 0.3x |
| 🧩 | k-means, 200,000 x 128, k=1,000 | 🟢 8.1x |
| 🧩 | k-means, 10,000 x 32, k=20 | 🔴 0.6x |
| 🧩 | PCA, 100,000 x 1,024, 50 components | 🟢 8.4x |
| 🧩 | PCA, 1,000,000 x 128, 50 components (covariance solver on the CPU) | 🔴 0.4x |
| 🗺️ | UMAP, MNIST, 70,000 x 784 | 🟢 1.4x |

Transfers are included. The first call of each kernel also compiles it, which takes 0.3 to 1.2 seconds
per algorithm. All measurements, with cuML's times:
[benchmarks](https://github.com/kfuangsung/kanok#benchmarks).

Results: search returns the CPU's hits (rows whose scores are equal up to rounding may swap), and
k-means the CPU's labels from the same starting centers. PCA computes in float32. Without a GPU,
calls raise `RuntimeError`.

License: MIT OR Apache-2.0.
