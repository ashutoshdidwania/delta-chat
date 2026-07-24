"""Base format adapter — Template Method + Adapter pattern.

Subclasses implement format-specific detect / extract / canonical mapping.
``load_document`` is shared and delegates to a ``DocumentStore``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from delta_chat.adapters.ingest.exceptions import UnsupportedFormatError
from delta_chat.domain.document import CanonicalDocument, DocumentBytes
from delta_chat.domain.enums import SourceFormat
from delta_chat.ports.ingest import DocumentStore, FormatAdapter

logger = logging.getLogger(__name__)

ExtractT = TypeVar("ExtractT")


class BaseFormatAdapter(FormatAdapter, Generic[ExtractT], ABC):
    """
    Abstract adapter every source format must implement.

    Contract
    --------
    load_document(pid)  → resolve raw bytes via the injected store
    detect_format()     → classify the loaded (or provided) document
    extract()           → format-specific intermediate payload
    to_canonical()      → map into the shared CanonicalDocument model

    ``supports`` / ``ingest`` are helpers for the composition root and services.
    """

    def __init__(
        self,
        store: DocumentStore,
        *,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._store = store
        self._log = logger_ or logging.getLogger(self.__class__.__module__)

    # ------------------------------------------------------------------
    # Required adapter surface
    # ------------------------------------------------------------------

    def load_document(self, pid: str) -> DocumentBytes:
        """Resolve a PID to raw document bytes + light metadata."""
        self._log.info("load_document.start", extra={"pid": pid, "adapter": type(self).__name__})
        document = self._store.resolve(pid)
        self._log.info(
            "load_document.done",
            extra={
                "pid": pid,
                "bytes": len(document.content),
                "source_filename": document.filename,
            },
        )
        return document

    @abstractmethod
    def detect_format(self, document: DocumentBytes | None = None) -> SourceFormat:
        """
        Detect the source format.

        If ``document`` is omitted, subclasses may raise — prefer passing bytes.
        Native adapters should return their format only when the document
        genuinely matches (e.g. text-layer PDF for NativePDFAdapter).
        """

    @abstractmethod
    def extract(self, document: DocumentBytes) -> ExtractT:
        """Extract format-specific content (text, geometry, metadata)."""

    @abstractmethod
    def to_canonical(self, document: DocumentBytes) -> CanonicalDocument:
        """Normalize a document into the format-agnostic canonical model."""

    # ------------------------------------------------------------------
    # FormatAdapter port
    # ------------------------------------------------------------------

    @abstractmethod
    def supports(self, source_format: SourceFormat) -> bool:
        """Whether this adapter handles the given format enum value."""

    # ------------------------------------------------------------------
    # Orchestration helpers
    # ------------------------------------------------------------------

    def ingest(self, pid: str) -> CanonicalDocument:
        """Full pipeline: load → detect → extract → canonical."""
        self._log.info("ingest.start", extra={"pid": pid, "adapter": type(self).__name__})
        document = self.load_document(pid)
        detected = self.detect_format(document)
        if not self.supports(detected):
            self._log.error(
                "ingest.unsupported_format",
                extra={"pid": pid, "detected": detected.value},
            )
            raise UnsupportedFormatError(
                f"{type(self).__name__} does not support format={detected.value!r} for pid={pid!r}"
            )
        canonical = self.to_canonical(document)
        self._log.info(
            "ingest.done",
            extra={
                "pid": pid,
                "format": canonical.source_format.value,
                "pages": canonical.page_count(),
                "text_blocks": canonical.text_block_count(),
                "geometries": canonical.geometry_count(),
            },
        )
        return canonical

    def _require_document(self, document: DocumentBytes | None) -> DocumentBytes:
        if document is None:
            raise UnsupportedFormatError(
                f"{type(self).__name__}.detect_format requires a DocumentBytes instance"
            )
        return document

    def _log_extra(self, **fields: Any) -> dict[str, Any]:
        return {"adapter": type(self).__name__, **fields}
