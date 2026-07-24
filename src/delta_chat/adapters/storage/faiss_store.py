"""FAISS vector store — cosine similarity via inner product on L2-normalized vectors."""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

from delta_chat.domain.chat import Chunk, RetrievedChunk
from delta_chat.domain.enums import CitationSource
from delta_chat.ports.retrieval import VectorStore

logger = logging.getLogger(__name__)


class FaissNotAvailableError(RuntimeError):
    pass


def _import_faiss() -> Any:
    try:
        import faiss  # type: ignore[import-untyped]
    except ImportError as exc:
        raise FaissNotAvailableError(
            "faiss is not installed. Install with: pip install 'delta-chat[retrieval]'"
        ) from exc
    return faiss


class FaissVectorStore(VectorStore):
    """
    In-memory FAISS index with parallel chunk metadata.

    Vectors are L2-normalized; ``IndexFlatIP`` then approximates cosine similarity.
    """

    def __init__(
        self,
        *,
        dimensions: int,
        logger_: logging.Logger | None = None,
    ) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        self._dims = dimensions
        self._log = logger_ or logger
        self._faiss = _import_faiss()
        self._index = self._faiss.IndexFlatIP(dimensions)
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def dimensions(self) -> int:
        return self._dims

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if not chunks:
            return
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self._dims:
            raise ValueError(
                f"expected vectors of shape (n, {self._dims}), got {matrix.shape}"
            )
        self._faiss.normalize_L2(matrix)
        self._index.add(matrix)
        self._chunks.extend(chunks)
        self._log.info(
            "faiss.upsert",
            extra={"added": len(chunks), "total": len(self._chunks)},
        )

    def search(
        self,
        vector: Sequence[float],
        *,
        k: int = 8,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if self._index.ntotal == 0:
            return []

        query = np.asarray([list(vector)], dtype=np.float32)
        if query.shape[1] != self._dims:
            raise ValueError(f"query dim {query.shape[1]} != store dim {self._dims}")
        self._faiss.normalize_L2(query)

        fetch_k = min(self._index.ntotal, max(k * 4, k))
        scores, indices = self._index.search(query, fetch_k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist(), strict=True):
            if idx < 0:
                continue
            chunk = self._chunks[idx]
            if filters and not _passes_filters(chunk, filters):
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(score),
                    rank=len(results) + 1,
                )
            )
            if len(results) >= k:
                break
        return results

    def clear(self) -> None:
        self._index.reset()
        self._chunks.clear()
        self._log.info("faiss.cleared")


def _passes_filters(chunk: Chunk, filters: dict[str, Any]) -> bool:
    sources = filters.get("sources")
    if sources is not None:
        allowed = {
            s if isinstance(s, CitationSource) else CitationSource(str(s)) for s in sources
        }
        if chunk.source not in allowed:
            return False
    pid = filters.get("pid")
    if pid is not None and chunk.pid != pid:
        return False
    page = filters.get("page")
    if page is not None and chunk.page != page:
        return False
    return True
