# ⚡ On the GPU

With [`kanok-gpu` installed](../installation.md#gpu), pass `device="cuda"`:

```python
import numpy as np
import kanok

X = np.random.default_rng(0).normal(size=(20_000, 64))

index = kanok.CosineIndex(X, device="cuda")      # exact search, the CPU's hits
ids, sims = index.search(X[:100], 10)

kanok.KMeans(100, device="cuda").fit(X)          # the CPU's labels from the same start
kanok.PCA(10, device="cuda").fit(X)              # randomized solver, float32
kanok.UMAP(device="cuda").fit_transform(X)       # exact neighbors; layout on the CPU
```

Arrays go in and come out as NumPy arrays. Without a GPU, calls raise `RuntimeError`; without
`kanok-gpu`, `ImportError`. Data must fit in the GPU's memory as `float32`.

The first call of each kernel compiles it, which takes 0.3 to 1.2 seconds per algorithm. Copying data
to the GPU takes time too, so small inputs are faster on the CPU:
[measurements](https://github.com/kfuangsung/kanok#benchmarks).

The kernels are written in Rust with [cuTile](https://github.com/NVIDIA/cuda-rust).
[How they work](https://github.com/kfuangsung/kanok/blob/main/crates/gpu/README.md) explains the CUDA
concepts in Python terms.

API: [kanok_gpu](../api/gpu.md).
