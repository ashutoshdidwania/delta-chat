"""Deterministic hashing embedder for tests / offline demos."""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Sequence

from delta_chat.ports.llm import EmbeddingProvider


class HashingEmbeddingProvider(EmbeddingProvider):
    """
    Deterministic lightweight embedder (no model download).

    Not for production retrieval quality — only for wiring / FAISS / eval offline.
    """

    def __init__(self, dimensions: int = 64) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be >= 8")
        self._dims = dimensions

    @property
    def dimensions(self) -> int:
        return self._dims

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            seed = hashlib.sha256(text.encode("utf-8")).digest()
            values: list[float] = []
            buf = seed
            while len(values) < self._dims:
                buf = hashlib.sha256(buf).digest()
                for i in range(0, len(buf), 4):
                    if len(values) >= self._dims:
                        break
                    (n,) = struct.unpack_from("!I", buf, i)
                    values.append((n / 0xFFFFFFFF) * 2.0 - 1.0)
            norm = math.sqrt(sum(v * v for v in values)) or 1.0
            vectors.append([v / norm for v in values])
        return vectors
