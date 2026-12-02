# kanok

> **Lai Kanok (ลายกนก)** is the flame-like pattern at the root of Thai ornamental art.
> Machine learning is about finding patterns in data.

Fast retrieval and classic ML algorithms, written from scratch in Rust, with Python bindings.

**Status: Phase A (retrieval).** BM25 keyword search, exact top-k cosine search and an HNSW
approximate nearest-neighbor index. Classic ML and GPU versions come later.

| Package | What it is |
|---|---|
| `kanok` | Python package (PyO3 bindings) |
| `kanok-core` | Rust library crate |

## Python

```python
import numpy as np
import kanok

# BM25 over pre-tokenized documents (Lucene IDF)
corpus = [["hello", "world"], ["i", "like", "pizza"], ["weather", "in", "thailand"]]
bm25 = kanok.BM25(corpus, k1=1.5, b=0.75)
bm25.get_scores(["pizza"])                          # ndarray (n_docs,)
idx, scores = bm25.top_k(["pizza", "weather"], 2)   # best first
idx, scores = bm25.top_k([["pizza"], ["hello"]], 2) # batch: (n_queries, k), in parallel

# Exact cosine top-k
emb = np.random.rand(10_000, 384).astype(np.float32)
index = kanok.CosineIndex(emb)
idx, sims = index.search(emb[0], 10)        # one query: (k,)
idx, sims = index.search(emb[:100], 10)     # batch: (100, k)

# HNSW approximate nearest neighbors (cosine)
hnsw = kanok.HNSW(dim=384, m=16, ef_construction=200, seed=42)
hnsw.add(emb)
idx, sims = hnsw.search(emb[:100], 10, ef=64)  # higher ef: better recall, slower
```

Heavy work releases the GIL. Inputs are cast to `float32`; results are `int64` indices and
scores sorted best first. Wrong dimensions or parameters raise `ValueError`.

## Rust

```rust
use kanok_core::retrieval::{Bm25, CosineIndex, Hnsw};

let bm25 = Bm25::builder().k1(1.2).b(0.75).build(corpus);   // Vec<Vec<String>>
let hits: Vec<(usize, f64)> = bm25.top_k(&query, 10);

let index = CosineIndex::from_array(embeddings.view())?;   // ndarray::ArrayView2<f32>
let hits = index.search_batch(queries.view(), 10)?;

let mut hnsw = Hnsw::builder().m(16).ef_construction(200).build(dim)?;
hnsw.add(embeddings.view())?;
let hits = hnsw.search(query.view(), 10, 64)?;
```

## How results are checked

| Algorithm | Reference | Check |
|---|---|---|
| BM25 | plain-Python Lucene BM25; `bm25s` (`method="lucene"`) | exact match (1e-12); bm25s drops the constant `(k1 + 1)` factor, so kanok = `(k1 + 1)` × bm25s and rankings are identical |
| Cosine top-k | NumPy (`normalize → @ → argsort`) | same indices, scores within 1e-5 |
| HNSW | exact search (`CosineIndex`); `hnswlib` with the same parameters | recall@10 ≥ 0.95 in tests; recall matches hnswlib at every `ef` |

`rank_bm25.BM25Okapi` uses a different IDF (with an epsilon floor), so it appears only in the
speed benchmark.

## Benchmarks

Intel i5-13400F (10 cores, 16 threads), Linux, NumPy 2.5 (OpenBLAS). Best of 7 runs.
Reproduce with `python crates/python/bench/bench_vs_python.py`; Rust-only numbers with
`cargo bench -p kanok-core`.

| Task | Baseline | kanok | Speed-up |
|---|---|---|---|
| BM25, 50,000 docs: build | rank_bm25: 591.0 ms | 436.4 ms | 1.4x |
| BM25, 50,000 docs: top-10 for 100 queries | rank_bm25: 2,863.7 ms | 1.9 ms | 1,541x |
| BM25, 50,000 docs: top-10 for 100 queries | bm25s: 26.3 ms | 1.9 ms | 14.2x |
| Cosine top-10, 100,000 x 384: 1 query | NumPy: 2.5 ms | 2.7 ms | 0.9x |
| Cosine top-10, 100,000 x 384: 100 queries | NumPy: 61.3 ms | 16.9 ms | 3.6x |
| HNSW ef=16 (recall@10 0.995), 50,000 x 128 clustered, 1000 queries | kanok exact: 41.6 ms | 2.5 ms | 16.7x |
| HNSW ef=64 (recall@10 1.000), 50,000 x 128 clustered, 1000 queries | kanok exact: 41.6 ms | 5.8 ms | 7.2x |
| HNSW build, 50,000 x 128 (1 thread) | hnswlib: 5,793 ms | 9,017 ms | 0.6x |
| HNSW ef=16, 1000 queries (hnswlib recall@10 0.978) | hnswlib: 1.8 ms | 2.3 ms | 0.8x |
| HNSW ef=64, 1000 queries (hnswlib recall@10 1.000) | hnswlib: 3.8 ms | 5.2 ms | 0.7x |

Notes:

- **BM25 build** time is mostly copying 50,000 tokenized documents from Python lists into Rust.
- **One cosine query** is limited by memory bandwidth, so it ties with NumPy. Batches win because
  each block of stored vectors is read once per tile of up to 256 queries.
- **HNSW** uses clustered data (closer to real embeddings). On pure 128-d Gaussian noise, recall is
  much lower for kanok and hnswlib alike. kanok is still slower than hnswlib's hand-tuned C++;
  parallel build and a flatter link layout are the next steps.

## Development

```bash
uv venv && source .venv/bin/activate
uv pip install maturin numpy pytest bm25s rank-bm25
maturin develop --release -m crates/python/Cargo.toml
pytest crates/python/tests
cargo test --workspace
```

If maturin complains that both `VIRTUAL_ENV` and `CONDA_PREFIX` are set, run `unset CONDA_PREFIX`.

Layout: `crates/core` is the pure-Rust library (`kanok-core`), `crates/python` the PyO3 bindings
(`kanok` on PyPI).

## License

MIT OR Apache-2.0.
