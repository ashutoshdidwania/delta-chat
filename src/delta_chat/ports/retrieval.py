"""Retrieval ports — chunk, store, retrieve over PIDs + delta report."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from delta_chat.domain.chat import Chunk, RetrievedChunk
from delta_chat.domain.document import CanonicalDocument
from delta_chat.domain.enums import CitationSource
from delta_chat.domain.report import DeltaReport


class Chunker(ABC):
    @abstractmethod
    def chunk_document(
        self,
        document: CanonicalDocument,
        *,
        source: CitationSource,
    ) -> list[Chunk]:
        raise NotImplementedError

    @abstractmethod
    def chunk_report(self, report: DeltaReport) -> list[Chunk]:
        raise NotImplementedError


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        vector: Sequence[float],
        *,
        k: int = 8,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        raise NotImplementedError


class Retriever(ABC):
    """Select relevant slices of PID A, PID B, and the delta report."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        *,
        sources: Sequence[CitationSource] | None = None,
        k: int = 8,
    ) -> list[RetrievedChunk]:
        raise NotImplementedError
