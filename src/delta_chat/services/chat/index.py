"""Retrieval index — embed & store Document A, Document B, and Delta Report."""

from __future__ import annotations

import logging

from delta_chat.domain.chat import RetrievalResult
from delta_chat.domain.document import CanonicalDocument
from delta_chat.domain.enums import CitationSource
from delta_chat.domain.report import DeltaReport
from delta_chat.ports.llm import EmbeddingProvider
from delta_chat.ports.retrieval import Chunker, Retriever, VectorStore
from delta_chat.services.chat.chunker import PageChunker
from delta_chat.services.chat.retriever import EmbeddingRetriever

logger = logging.getLogger(__name__)


class RetrievalIndex:
    """
    Build and query a multi-source index (PID A + PID B + delta report).

    Embedder and vector store are **required** (injected by the composition root).
    """

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider,
        store: VectorStore,
        chunker: Chunker | None = None,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._log = logger_ or logger
        self._chunker = chunker or PageChunker(logger_=self._log)
        self._embedder = embedder
        self._store = store
        self._retriever: Retriever | None = None
        self._indexed = {
            CitationSource.PID_A: False,
            CitationSource.PID_B: False,
            CitationSource.DELTA_REPORT: False,
        }
        self._chunk_count = 0

    @property
    def store(self) -> VectorStore:
        return self._store

    @property
    def has_content(self) -> bool:
        return self._chunk_count > 0

    @property
    def retriever(self) -> EmbeddingRetriever:
        if self._retriever is None:
            self._retriever = EmbeddingRetriever(
                self._store, self._embedder, logger_=self._log
            )
        return self._retriever  # type: ignore[return-value]

    def clear(self) -> None:
        self._store.clear()
        self._indexed = {k: False for k in self._indexed}
        self._chunk_count = 0
        self._log.info("retrieval_index.cleared")

    def index_document(
        self,
        document: CanonicalDocument,
        *,
        source: CitationSource,
    ) -> int:
        if source not in (CitationSource.PID_A, CitationSource.PID_B):
            raise ValueError("document source must be PID_A or PID_B")
        chunks = self._chunker.chunk_document(document, source=source)
        return self._upsert(chunks, source=source)

    def index_report(self, report: DeltaReport) -> int:
        chunks = self._chunker.chunk_report(report)
        return self._upsert(chunks, source=CitationSource.DELTA_REPORT)

    def index_pair(
        self,
        doc_a: CanonicalDocument,
        doc_b: CanonicalDocument,
        report: DeltaReport,
        *,
        clear: bool = True,
    ) -> dict[str, int]:
        if clear:
            self.clear()
        counts = {
            "pid_a": self.index_document(doc_a, source=CitationSource.PID_A),
            "pid_b": self.index_document(doc_b, source=CitationSource.PID_B),
            "delta_report": self.index_report(report),
        }
        self._log.info("retrieval_index.pair_done", extra=counts)
        return counts

    def retrieve(
        self,
        query: str,
        *,
        sources: list[CitationSource] | None = None,
        k: int = 8,
    ) -> RetrievalResult:
        return self.retriever.retrieve_with_citations(query, sources=sources, k=k)

    def _upsert(self, chunks: list, *, source: CitationSource) -> int:
        if not chunks:
            # Do not mark as indexed when empty — callers can detect missing sources.
            return 0
        vectors = self._embedder.embed([c.text for c in chunks])
        self._store.upsert(chunks, vectors)
        self._indexed[source] = True
        self._chunk_count += len(chunks)
        return len(chunks)
