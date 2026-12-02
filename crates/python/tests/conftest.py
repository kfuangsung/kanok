import numpy as np
import pytest


def zipf_corpus(n_docs: int, vocab: int, seed: int, min_len: int = 5, max_len: int = 60):
    """Synthetic tokenized corpus with a Zipf-like term distribution."""
    rng = np.random.default_rng(seed)
    probs = 1.0 / np.arange(1, vocab + 1)
    probs /= probs.sum()
    lens = rng.integers(min_len, max_len, size=n_docs)
    return [[f"t{i}" for i in rng.choice(vocab, size=n, p=probs)] for n in lens]


@pytest.fixture(scope="session")
def corpus():
    return zipf_corpus(n_docs=500, vocab=300, seed=0)


@pytest.fixture(scope="session")
def queries():
    return zipf_corpus(n_docs=30, vocab=300, seed=1, min_len=1, max_len=6)
