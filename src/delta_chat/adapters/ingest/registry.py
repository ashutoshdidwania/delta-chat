"""Format adapter registry — open for extension, closed for modification.

Register any ``FormatAdapter`` (native PDF, scanned PDF, DWG, future formats).
Ingestion services resolve by ``SourceFormat`` or probe ``detect_format``.
Adding a new format = register another adapter; no service code changes.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence

from delta_chat.adapters.ingest.exceptions import UnsupportedFormatError
from delta_chat.domain.document import CanonicalDocument, DocumentBytes
from delta_chat.domain.enums import SourceFormat
from delta_chat.ports.ingest import FormatAdapter, FormatDetector

logger = logging.getLogger(__name__)


class AdapterRegistry(FormatDetector):
    """
    Composite detector + router over format adapters.

    Lookup order for ``ingest_bytes``:
      1. Ask each adapter's ``detect_format`` until one accepts
      2. Fall back to ``supports(detected)`` if an external detector is used
    """

    def __init__(
        self,
        adapters: Sequence[FormatAdapter],
        *,
        logger_: logging.Logger | None = None,
    ) -> None:
        if not adapters:
            raise ValueError("AdapterRegistry requires at least one adapter")
        self._adapters: list[FormatAdapter] = list(adapters)
        self._log = logger_ or logger

    def register(self, adapter: FormatAdapter) -> None:
        """Hot-plug a new format adapter (extension without core changes)."""
        self._adapters.append(adapter)
        self._log.info(
            "registry.adapter_registered",
            extra={"adapter": type(adapter).__name__, "count": len(self._adapters)},
        )

    def adapters(self) -> tuple[FormatAdapter, ...]:
        return tuple(self._adapters)

    def get_for_format(self, source_format: SourceFormat) -> FormatAdapter:
        for adapter in self._adapters:
            if adapter.supports(source_format):
                return adapter
        raise UnsupportedFormatError(f"No adapter registered for format={source_format.value!r}")

    def detect(self, document: DocumentBytes) -> SourceFormat:
        errors: list[str] = []
        for adapter in self._adapters:
            detect = getattr(adapter, "detect_format", None)
            if detect is None:
                continue
            try:
                detected = detect(document)
                self._log.info(
                    "registry.detected",
                    extra={
                        "pid": document.pid,
                        "format": detected.value,
                        "adapter": type(adapter).__name__,
                    },
                )
                return detected
            except UnsupportedFormatError as exc:
                errors.append(f"{type(adapter).__name__}: {exc}")
                continue
        raise UnsupportedFormatError(
            f"No adapter could detect format for pid={document.pid!r}. "
            + (" | ".join(errors) if errors else "no detectors tried")
        )

    def to_canonical(self, document: DocumentBytes) -> CanonicalDocument:
        """Detect format, select adapter, normalize to canonical."""
        for adapter in self._adapters:
            detect = getattr(adapter, "detect_format", None)
            if detect is None:
                continue
            try:
                detected = detect(document)
            except UnsupportedFormatError:
                continue
            if not adapter.supports(detected):
                continue
            self._log.info(
                "registry.to_canonical",
                extra={
                    "pid": document.pid,
                    "format": detected.value,
                    "adapter": type(adapter).__name__,
                },
            )
            return adapter.to_canonical(document)
        raise UnsupportedFormatError(
            f"No adapter could convert pid={document.pid!r} to canonical form"
        )

    def __iter__(self) -> Iterable[FormatAdapter]:
        return iter(self._adapters)
