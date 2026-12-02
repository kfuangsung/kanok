import math

import bm25s
import numpy as np
import pytest
from bm25s.tokenization import Tokenized

import kanok


def reference_scores(corpus, query, k1=1.5, b=0.75):
    """Plain-Python Lucene BM25, written straight from the formula."""
    n = len(corpus)
    avgdl = sum(map(len, corpus)) / n
    df = {}
    for doc in corpus:
        for t in set(doc):
            df[t] = df.get(t, 0) + 1
    scores = np.zeros(n)
    for i, doc in enumerate(corpus):
        for t in query:
            if t not in df:
                continue
            f = doc.count(t)
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(doc) / avgdl))
    return scores


@pytest.mark.parametrize("k1,b", [(1.5, 0.75), (1.2, 0.75), (0.9, 0.4), (2.0, 1.0), (1.5, 0.0)])
def test_matches_reference(corpus, queries, k1, b):
    bm25 = kanok.BM25(corpus, k1=k1, b=b)
    for q in queries:
        np.testing.assert_allclose(bm25.get_scores(q), reference_scores(corpus, q, k1, b), rtol=1e-12, atol=1e-12)


def test_matches_bm25s_lucene(corpus, queries):
    """bm25s's Lucene variant drops the constant (k1 + 1) factor: same ranking, scaled scores."""
    k1, b = 1.5, 0.75
    vocab = {t: i for i, t in enumerate(sorted({t for d in corpus for t in d}))}
    ref = bm25s.BM25(method="lucene", k1=k1, b=b)
    ref.index(Tokenized(ids=[[vocab[t] for t in d] for d in corpus], vocab=vocab), show_progress=False)
    bm25 = kanok.BM25(corpus, k1=k1, b=b)
    for q in queries:
        q = [t for t in q if t in vocab]  # bm25s rejects unknown tokens
        if not q:
            continue
        expected = ref.get_scores(q).astype(np.float64) * (k1 + 1)
        np.testing.assert_allclose(bm25.get_scores(q), expected, rtol=1e-5, atol=1e-6)  # bm25s is float32


def test_top_k_single_and_batch(corpus, queries):
    bm25 = kanok.BM25(corpus)
    idx, scores = bm25.top_k(queries[0], 10)
    full = bm25.get_scores(queries[0])
    assert idx.dtype == np.int64 and idx.shape == (10,)
    np.testing.assert_array_equal(scores, full[idx])
    assert np.all(np.diff(scores) <= 0)
    np.testing.assert_allclose(scores, np.sort(full)[::-1][:10])

    bidx, bscores = bm25.top_k(queries, 10)
    assert bidx.shape == bscores.shape == (len(queries), 10)
    np.testing.assert_array_equal(bidx[0], idx)


def test_batch_scores(corpus, queries):
    bm25 = kanok.BM25(corpus)
    batch = bm25.get_batch_scores(queries)
    assert batch.shape == (len(queries), len(corpus))
    for row, q in zip(batch, queries):
        np.testing.assert_array_equal(row, bm25.get_scores(q))


def test_small_and_edge_cases():
    bm25 = kanok.BM25([["a", "b"], ["b"]])
    assert len(bm25) == 2
    assert bm25.get_scores(["zzz"]).tolist() == [0.0, 0.0]
    idx, _ = bm25.top_k(["b"], 5)  # k capped at n_docs
    assert idx.tolist() == [1, 0]
    empty = kanok.BM25([])
    assert len(empty) == 0 and empty.get_scores(["a"]).shape == (0,)


@pytest.mark.parametrize("kwargs", [{"k1": -1.0}, {"b": 1.5}, {"b": -0.1}, {"k1": float("nan")}])
def test_rejects_bad_params(kwargs):
    with pytest.raises(ValueError):
        kanok.BM25([["a"]], **kwargs)


def test_rejects_untokenized_input():
    with pytest.raises(TypeError):
        kanok.BM25(["not tokenized"])
