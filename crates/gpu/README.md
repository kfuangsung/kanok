# ⚡ kanok-gpu

CUDA versions of [kanok](https://github.com/kfuangsung/kanok)'s algorithms, with kernels written
in 🦀 Rust ([cuTile](https://github.com/NVIDIA/cuda-rust)):

- 🔎 **Exact vector search** (`FlatIndex`): cosine or Euclidean, the same hits as on the CPU
- 🧩 **k-means** (`kmeans`): the CPU's labels from the same starting centers
- 🧩 **PCA** (`pca`): the randomized solver
- 🗺️ **Nearest neighbors of every row** (`knn`), for UMAP
- ✖️ **Matrix products** (`gemm`)

```rust
use kanok_gpu::{FlatIndex, Metric};

let mut index = FlatIndex::new(384, Metric::Cosine)?;
index.add(embeddings.view())?;                           // ndarray::ArrayView2<f32>
let hits = index.search_batch(queries.view(), 10)?;      // (row, similarity), best first
```

🐍 From Python: `pip install kanok kanok-gpu`, then `device="cuda"`. 📊
[Benchmarks](https://github.com/kfuangsung/kanok#benchmarks).

## 📦 Requirements

Linux x86_64, an NVIDIA GPU from Ampere on (tested on an RTX 3060), a driver for CUDA 13, and
NVIDIA's `tileiras` compiler, which turns the kernels into GPU code the first time each one runs
(0.2 to 1.2 seconds): `pip install nvidia-cuda-tileiras` and set `CUTILE_TILEIRAS_PATH`, or a CUDA
13.3+ toolkit. The GPU must have room for the data in float32; otherwise you get an error.

cuTile is an early-stage project, so its versions are pinned exactly.

## 🧠 CUDA concepts used here

For readers who know Python and NumPy:

| Concept | What it is | In Python terms |
|---|---|---|
| **Kernel** | A function that the GPU runs many times at once | The body of a `for` loop, without the loop |
| **Tile** | A small block of a matrix that one run works on, such as 64 x 128 values | `A[i*64:(i+1)*64, j*128:(j+1)*128]` |
| **`get_tile_block_id`** | Which tile this run is for | The loop variables `i, j` |
| **`mma`** | Multiply two tiles and add to a third, on the GPU's tensor cores | `acc += x @ y` |
| **Transfer** | Copying between the computer's memory and the GPU's, often slower than computing | Reading a file before working on it |
| **JIT compilation** | The kernel is compiled on its first call, for the GPU at hand | `numba.jit` |
| **Synchronizing** | Waiting for the GPU, which works on its own once started | `await` |

The matrix product shows most of them. This runs once per 64 x 128 tile of the result, thousands at
the same time:

```python
def tile(i, j):                                   # the kernel
    acc = np.zeros((64, 128))
    for k in range(ceil(inner / 16)):             # 16 columns of x and rows of y at a time
        acc += x[i*64:(i+1)*64, k*16:(k+1)*16] @ y[k*16:(k+1)*16, j*128:(j+1)*128]
    z[i*64:(i+1)*64, j*128:(j+1)*128] = acc
```

Four ideas do most of the work:

- **Copy little.** A search computes every score on the GPU, but returns one number per block of 16 to
  128 rows: its best score. The `k`-th largest of these tells which blocks can hold the top `k`, and
  the CPU scores those few again.
- **Compute in float32, decide in float64.** Where rounding could change an answer, k-means and search
  ask the CPU: for about 230 of 1,000,000 rows per k-means iteration.
- **Keep data on the GPU.** It's uploaded once per fit. PCA's large matrices never come back; only
  small ones, such as 60 x 60, do.
- **Split long sums.** `Xᵀ Y` with a million rows and few columns has only a few result tiles, so
  nothing would run at the same time. Parts of the rows get tiles of their own, and the CPU adds them
  up in float64.

## 🚫 Not on the GPU

- **Linear regression** by normal equations: in float32 the coefficients were off by 5e-4 at
  condition number 1,000 and by 3% at 10,000 (kanok on the CPU: 1e-13).
- **BM25**: 100 queries on 50,000 documents take 1.9 ms on the CPU. Putting the 64 most common terms
  (96% of the work on this synthetic corpus) on the GPU as a dense matrix took 0.66 ms before handling
  the other terms; with 256 terms it took 1.9 ms. The rest wasn't built.
- **UMAP's layout, and PCA's covariance solver**, which is fast on the CPU.

## 🛠️ Building

Needs Rust 1.89+, and CUDA 13 headers and libclang, which pip provides:

```bash
uv pip install maturin nvidia-cuda-runtime nvidia-cuda-crt nvidia-cuda-tileiras nvidia-curand libclang
source crates/gpu/env.sh      # in the environment with those packages
cargo test --release --manifest-path crates/gpu/Cargo.toml
maturin develop --release -m crates/gpu-python/Cargo.toml && pytest crates/gpu-python/tests
python crates/gpu-python/bench/bench_gpu.py
```

Tests that need a GPU are skipped without one; `KANOK_GPU_REQUIRED=1` makes that an error.

License: MIT OR Apache-2.0.
