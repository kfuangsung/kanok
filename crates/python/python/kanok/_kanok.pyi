from typing import Sequence, overload

import numpy as np
import numpy.typing as npt

__version__: str

class BM25:
    """Okapi BM25 with Lucene's IDF over pre-tokenized documents."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None: ...
    def get_scores(self, query: Sequence[str]) -> npt.NDArray[np.float64]: ...
    def get_batch_scores(self, queries: Sequence[Sequence[str]]) -> npt.NDArray[np.float64]: ...
    @overload
    def top_k(self, query: Sequence[str], k: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]: ...
    @overload
    def top_k(
        self, query: Sequence[Sequence[str]], k: int
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]: ...
    def __len__(self) -> int: ...
