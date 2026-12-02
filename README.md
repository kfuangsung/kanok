# kanok

> **Lai Kanok (ลายกนก)** is the flame-like pattern at the root of Thai ornamental art.
> Machine learning is about finding patterns in data.

Fast retrieval and classic ML algorithms, written from scratch in Rust, with Python bindings.

**Status: work in progress (Phase A, retrieval).**

## Python

```python
import kanok

# BM25 over pre-tokenized documents (Lucene IDF)
corpus = [["hello", "world"], ["i", "like", "pizza"], ["weather", "in", "thailand"]]
bm25 = kanok.BM25(corpus, k1=1.5, b=0.75)
bm25.get_scores(["pizza"])                          # ndarray (n_docs,)
idx, scores = bm25.top_k(["pizza", "weather"], 2)   # best first
idx, scores = bm25.top_k([["pizza"], ["hello"]], 2) # batch: (n_queries, k), in parallel
```

## Development

```bash
uv venv && source .venv/bin/activate
uv pip install maturin numpy pytest bm25s rank-bm25
maturin develop --release -m crates/python/Cargo.toml
pytest crates/python/tests
cargo test --workspace
```

If maturin complains that both `VIRTUAL_ENV` and `CONDA_PREFIX` are set, run `unset CONDA_PREFIX`.

## License

MIT OR Apache-2.0.
