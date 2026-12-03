"""CUDA versions of kanok's algorithms, with kernels written in Rust (cuTile).

Kernels are compiled the first time they run. Use them through ``device="cuda"`` on
kanok's classes, or directly.
"""

from __future__ import annotations

import os as _os
from pathlib import Path as _Path


def _find_tileiras() -> None:
    """Points cuTile at the ``tileiras`` from pip, unless something is set already."""
    if any(_os.environ.get(v) for v in ("CUTILE_TILEIRAS_PATH", "CUDA_TOOLKIT_PATH", "CUDA_HOME")):
        return
    try:
        import nvidia
    except ImportError:
        return
    for root in nvidia.__path__:
        for path in sorted(_Path(root).glob("cu*/bin/tileiras")):
            _os.environ["CUTILE_TILEIRAS_PATH"] = str(path)
            return


_find_tileiras()

from kanok_gpu._kanok_gpu import (  # noqa: E402
    FlatIndex,
    __version__,
    gemm,
    is_available,
    kmeans_fit,
    knn,
    pca_fit,
)

__all__ = ["CosineIndex", "FlatIndex", "__version__", "gemm", "is_available", "kmeans_fit", "knn", "pca_fit"]


class CosineIndex(FlatIndex):
    """``kanok.CosineIndex`` on the GPU: same methods, same results.

    Args:
        embeddings: 2-D array ``(n, dim)``; cast to float32. Values must be finite.
    """

    def __new__(cls, embeddings):
        import numpy as np

        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2-D, got {embeddings.ndim}-D")
        return super().__new__(cls, embeddings.shape[1], "cosine")

    def __init__(self, embeddings):
        self.add(embeddings)

    def __repr__(self) -> str:
        return f"CosineIndex(n={len(self)}, dim={self.dim}, device='cuda')"
