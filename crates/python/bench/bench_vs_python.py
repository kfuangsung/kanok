"""Speed of kanok vs the usual Python tools. Prints a Markdown table.

    python crates/python/bench/bench_vs_python.py [--quick]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
from conftest import zipf_corpus  # noqa: E402

import kanok  # noqa: E402


def timeit(fn, repeat: int = 7) -> float:
    """Best wall time of `repeat` runs after one warm-up, in seconds."""
    fn()
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def fmt(seconds: float) -> str:
    return f"{seconds * 1e3:,.1f} ms" if seconds < 10 else f"{seconds:,.1f} s"


rows: list[tuple[str, str, str, str]] = []


def row(task: str, baseline: str, t_base: float, t_kanok: float) -> None:
    rows.append((task, f"{baseline}: {fmt(t_base)}", f"kanok: {fmt(t_kanok)}", f"{t_base / t_kanok:,.1f}x"))


def bench_bm25(n_docs: int, n_queries: int) -> None:
    import bm25s
    from bm25s.tokenization import Tokenized
    from rank_bm25 import BM25Okapi

    corpus = zipf_corpus(n_docs, vocab=20_000, seed=0, min_len=20, max_len=200)
    queries = zipf_corpus(n_queries, vocab=20_000, seed=1, min_len=2, max_len=6)
    label = f"BM25, {n_docs:,} docs"

    t_kanok = timeit(lambda: kanok.BM25(corpus), 3)
    t_rank = timeit(lambda: BM25Okapi(corpus), 3)
    row(f"{label}: build", "rank_bm25", t_rank, t_kanok)

    ours, rank = kanok.BM25(corpus), BM25Okapi(corpus)
    t_kanok = timeit(lambda: ours.top_k(queries, 10))
    t_rank = timeit(lambda: [np.argsort(-rank.get_scores(q))[:10] for q in queries], 2)
    row(f"{label}: top-10 for {n_queries} queries", "rank_bm25", t_rank, t_kanok)

    vocab = {t: i for i, t in enumerate(sorted({t for d in corpus for t in d}))}
    tok = Tokenized(ids=[[vocab[t] for t in d] for d in corpus], vocab=vocab)
    ref = bm25s.BM25(method="lucene")
    ref.index(tok, show_progress=False)
    known = [[t for t in q if t in vocab] or [next(iter(vocab))] for q in queries]
    t_bm25s = timeit(lambda: ref.retrieve(known, k=10, show_progress=False, n_threads=0))
    row(f"{label}: top-10 for {n_queries} queries", "bm25s", t_bm25s, t_kanok)


def bench_cosine(n: int, dim: int, n_queries: int) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, dim), dtype=np.float32)
    q = rng.standard_normal((n_queries, dim), dtype=np.float32)
    label = f"Cosine top-10, {n:,} x {dim}"

    xn = x / np.linalg.norm(x, axis=1, keepdims=True)

    def numpy_search(queries):
        qn = queries / np.linalg.norm(queries, axis=-1, keepdims=True)
        sims = qn @ xn.T
        part = np.argpartition(-sims, 10, axis=-1)[..., :10]
        order = np.argsort(-np.take_along_axis(sims, part, axis=-1), axis=-1)
        return np.take_along_axis(part, order, axis=-1)

    index = kanok.CosineIndex(x)
    row(f"{label}: 1 query", "NumPy", timeit(lambda: numpy_search(q[0])), timeit(lambda: index.search(q[0], 10)))
    row(
        f"{label}: {n_queries} queries",
        "NumPy",
        timeit(lambda: numpy_search(q)),
        timeit(lambda: index.search(q, 10)),
    )


def clustered(n: int, dim: int, centers: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Points around random centers: closer to real embeddings than pure noise.

    Pure Gaussian noise in 128-d is a worst case for every graph index (hnswlib
    included): neighbors are barely closer than everything else.
    """
    return (centers[rng.integers(0, len(centers), n)] + rng.standard_normal((n, dim))).astype(np.float32)


def bench_hnsw(n: int, dim: int, n_queries: int) -> None:
    rng = np.random.default_rng(1)
    centers = 3 * rng.standard_normal((n // 100, dim))
    x = clustered(n, dim, centers, rng)
    q = clustered(n_queries, dim, centers, rng)
    exact = kanok.CosineIndex(x)
    truth, _ = exact.search(q, 10)
    t_exact = timeit(lambda: exact.search(q, 10))

    hnsw = kanok.HNSW(dim)
    t = time.perf_counter()
    hnsw.add(x)
    build = time.perf_counter() - t
    for ef in (16, 64):
        found, _ = hnsw.search(q, 10, ef=ef)
        rec = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
        t_hnsw = timeit(lambda: hnsw.search(q, 10, ef=ef))
        row(f"HNSW ef={ef} (recall@10 {rec:.3f}), {n:,} x {dim} clustered, {n_queries} queries", "kanok exact", t_exact, t_hnsw)

    try:  # optional reference implementation
        import hnswlib
    except ImportError:
        print("hnswlib not installed: skipping that comparison", file=sys.stderr)
        return
    ref = hnswlib.Index(space="cosine", dim=dim)
    ref.init_index(max_elements=n, M=16, ef_construction=200, random_seed=42)
    ref.set_num_threads(1)  # kanok builds on one thread too
    t = time.perf_counter()
    ref.add_items(x)
    row(f"HNSW build, {n:,} x {dim} (1 thread)", "hnswlib", time.perf_counter() - t, build)
    ref.set_num_threads(os.cpu_count() or 1)
    for ef in (16, 64):
        ref.set_ef(ef)
        found, _ = ref.knn_query(q, k=10)
        rec = np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])
        t_ref = timeit(lambda: ref.knn_query(q, k=10))
        t_hnsw = timeit(lambda: hnsw.search(q, 10, ef=ef))
        row(f"HNSW ef={ef}, {n_queries} queries (hnswlib recall@10 {rec:.3f})", "hnswlib", t_ref, t_hnsw)


def bench_linear_models(n: int, d: int) -> None:
    """kanok vs scikit-learn fit times, with the largest coefficient difference."""
    try:
        from sklearn import linear_model as sk
        from sklearn.datasets import make_classification, make_regression
    except ImportError:
        print("scikit-learn not installed: skipping linear models", file=sys.stderr)
        return
    X, y = make_regression(n_samples=n, n_features=d, n_informative=d // 4, noise=5.0, random_state=0)
    Xc, yc = make_classification(n_samples=n, n_features=d, n_informative=d // 4, random_state=0)
    cases = [
        ("LinearRegression", kanok.LinearRegression(), sk.LinearRegression(), X, y),
        ("Ridge", kanok.Ridge(1.0), sk.Ridge(1.0), X, y),
        ("Lasso alpha=1", kanok.Lasso(1.0), sk.Lasso(1.0), X, y),
        ("LogisticRegression", kanok.LogisticRegression(), sk.LogisticRegression(), Xc, yc),
    ]
    for name, ours, ref, Xi, yi in cases:
        t_ref = timeit(lambda: ref.fit(Xi, yi), 3)
        t_ours = timeit(lambda: ours.fit(Xi, yi), 3)
        diff = float(np.max(np.abs(np.ravel(ours.coef_) - np.ravel(ref.coef_))))
        row(f"{name} fit, {n:,} x {d} (max coef diff {diff:.1e})", "scikit-learn", t_ref, t_ours)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="smaller sizes")
    s = 10 if p.parse_args().quick else 1
    print(f"threads: {os.cpu_count()}, numpy {np.__version__}, kanok {kanok.__version__}", file=sys.stderr)
    bench_bm25(50_000 // s, 100)
    bench_cosine(100_000 // s, 384, 100)
    bench_hnsw(50_000 // s, 128, 1000)
    bench_linear_models(100_000 // s, 100)

    print("| Task | Baseline | kanok | Speed-up |")
    print("|---|---|---|---|")
    for task, base, ours, speed in rows:
        print(f"| {task} | {base} | {ours.removeprefix('kanok: ')} | {speed} |")


if __name__ == "__main__":
    main()
