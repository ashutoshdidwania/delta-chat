"""Ingestion ports — resolve PIDs and normalize formats into canonical docs."""

from __future__ import annotations

from abc import ABC, abstractmethod

from delta_chat.domain.document import CanonicalDocument, DocumentBytes
from delta_chat.domain.enums import SourceFormat


class DocumentStore(ABC):
    """Resolves a PID to raw bytes + metadata. Swap FS / S3 / DB later."""

    @abstractmethod
    def resolve(self, pid: str) -> DocumentBytes:
        raise NotImplementedError

    @abstractmethod
    def put(
        self,
        pid: str,
        content: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        revision_label: str | None = None,
    ) -> DocumentBytes:
        raise NotImplementedError


class FormatDetector(ABC):
    """Detect source format from bytes (and optional filename hint)."""

    @abstractmethod
    def detect(self, document: DocumentBytes) -> SourceFormat:
        raise NotImplementedError


class FormatAdapter(ABC):
    """
    One interface, N formats.

    Every format (native PDF, scanned PDF, DWG) implements this.
    Adapters must not leak format-specific types past the boundary.
    """

    @abstractmethod
    def supports(self, source_format: SourceFormat) -> bool:
        raise NotImplementedError

    @abstractmethod
    def to_canonical(self, document: DocumentBytes) -> CanonicalDocument:
        raise NotImplementedError
