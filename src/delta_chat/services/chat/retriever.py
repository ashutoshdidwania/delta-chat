"""Grounded retriever — FAISS + embeddings, no LLM dependency."""

from __future__ import annotations

import logging
from typing import Sequence

from delta_chat.domain.chat import RetrievedChunk, RetrievalResult
from delta_chat.domain.enums import CitationSource
from delta_chat.ports.llm import EmbeddingProvider
from delta_chat.ports.retrieval import Retriever, VectorStore
from delta_chat.services.chat.chunker import citations_from_retrieved

logger = logging.getLogger(__name__)


class EmbeddingRetriever(Retriever):
    """
    Query-time retrieval over an already-built vector index.

    Independent from any ``LLMProvider`` — returns chunks + citations only.
    Name is store-agnostic (FAISS, in-memory, etc.).
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: EmbeddingProvider,
        *,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._log = logger_ or logger

    def retrieve(
        self,
        query: str,
        *,
        sources: Sequence[CitationSource] | None = None,
        k: int = 8,
    ) -> list[RetrievedChunk]:
        return self.retrieve_with_citations(query, sources=sources, k=k).chunks

    def retrieve_with_citations(
        self,
        query: str,
        *,
        sources: Sequence[CitationSource] | None = None,
        k: int = 8,
    ) -> RetrievalResult:
        if not query.strip():
            return RetrievalResult(query=query, chunks=[], citations=[])

        vector = self._embedder.embed([query])[0]
        filters = {"sources": list(sources)} if sources else None
        chunks = self._store.search(vector, k=k, filters=filters)
        citations = citations_from_retrieved(chunks)
        self._log.info(
            "retrieve.done",
            extra={
                "query_chars": len(query),
                "k": k,
                "hits": len(chunks),
                "sources": [s.value for s in sources] if sources else "all",
            },
        )
        return RetrievalResult(query=query, chunks=chunks, citations=citations)

# Backward-compatible alias
FaissRetriever = EmbeddingRetriever

