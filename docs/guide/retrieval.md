# 🔎 Retrieval

## BM25

Keyword search over documents that are already split into words, with Lucene's IDF:

```python
import kanok

corpus = [["hello", "world"], ["i", "like", "pizza"], ["weather", "in", "thailand"]]
bm25 = kanok.BM25(corpus, k1=1.5, b=0.75)

bm25.get_scores(["pizza"])                           # one score per document
idx, scores = bm25.top_k(["pizza", "weather"], 2)    # best first
idx, scores = bm25.top_k([["pizza"], ["hello"]], 2)  # many queries, in parallel
```

## Exact cosine search

```python
import numpy as np

emb = np.random.default_rng(0).random((10_000, 384), dtype=np.float32)
index = kanok.CosineIndex(emb)

idx, sims = index.search(emb[0], 10)     # one query: shape (10,)
idx, sims = index.search(emb[:100], 10)  # batch: shape (100, 10)
```

## HNSW: approximate search

```python
hnsw = kanok.HNSW(dim=384, m=16, ef_construction=200, seed=42)  # metric="cosine" or "euclidean"
hnsw.add(emb, parallel=True)                                    # all cores

idx, sims = hnsw.search(emb[:100], 10, ef=64)
```

A higher `ef` finds more of the true neighbors and takes longer.

Vectors are cast to `float32`. Results are `int64` indices and scores, best first; wrong dimensions or
parameters raise `ValueError`.

API: {class}`kanok.BM25`, {class}`kanok.CosineIndex`, {class}`kanok.HNSW`.
