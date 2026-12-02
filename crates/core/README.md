# kanok-core

Fast retrieval algorithms written from scratch in Rust: BM25 (Lucene IDF), exact top-k cosine
search (rayon + GEMM tiles) and an HNSW approximate nearest-neighbor index.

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

Python bindings: `pip install kanok`. Benchmarks and details:
<https://github.com/kfuangsung/kanok>.

License: MIT OR Apache-2.0.
