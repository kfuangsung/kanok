"""Vector search."""

from __future__ import annotations

from kanok import _kanok
from kanok._base import _check_device

__all__ = ["CosineIndex"]


class CosineIndex(_kanok.CosineIndex):
    """Exact top-k cosine similarity search over dense vectors (brute force, parallel).

    Args:
        embeddings: 2-D array ``(n, dim)``; cast to float32.
        device: ``"cpu"``, or ``"cuda"`` for the GPU version (needs ``kanok-gpu``;
            gives a ``kanok_gpu.CosineIndex`` with the same methods).
    """

    def __new__(cls, embeddings, device: str = "cpu"):
        gpu = _check_device(device)
        if gpu is not None:
            return gpu.CosineIndex(embeddings)
        return super().__new__(cls, embeddings)
