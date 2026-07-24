"""DWG / DXF format adapter — real interface, swappable CAD backend.

``DWGAdapter`` always speaks ``BaseFormatAdapter`` / ``CanonicalDocument``.
CAD parsing is delegated to a ``DwgBackend`` port:

* ``StubDwgBackend`` — typed stub (or NotImplementedError)
* ``EzdxfDwgBackend`` — ezdxf (DXF; DWG via ODA when present)
* Future ODA / LibreDWG / commercial parsers — implement ``DwgBackend`` only

Services depend on ``FormatAdapter`` / ``AdapterRegistry``, never on ezdxf.
"""

from __future__ import annotations

import hashlib
import logging

from delta_chat.adapters.ingest.base import BaseFormatAdapter
from delta_chat.adapters.ingest.dwg_backend import (
    StubDwgBackend,
    build_dwg_backend,
    looks_like_dwg,
)
from delta_chat.adapters.ingest.exceptions import ExtractionError, UnsupportedFormatError
from delta_chat.domain.document import (
    CanonicalDocument,
    Confidence,
    ConfidenceSource,
    DocumentBytes,
    DocumentMetadata,
    Page,
    PageMetadata,
    RevisionInfo,
)
from delta_chat.domain.enums import SourceFormat
from delta_chat.domain.geometry import CoordinateUnit
from delta_chat.ports.dwg import DwgBackend, DwgExtraction
from delta_chat.ports.ingest import DocumentStore

logger = logging.getLogger(__name__)


class DWGAdapter(BaseFormatAdapter[DwgExtraction]):
    """
    Format adapter for AutoCAD DWG / DXF drawings.

    The adapter contract is complete and stable. Parsing capability comes
    entirely from the injected ``DwgBackend`` — replace the backend to
    upgrade from stub → ezdxf → production CAD toolkit with zero changes
    to ingest services, delta engine, or chat.
    """

    def __init__(
        self,
        store: DocumentStore,
        *,
        backend: DwgBackend | None = None,
        logger_: logging.Logger | None = None,
    ) -> None:
        super().__init__(store, logger_=logger_ or logger)
        self._backend = backend or build_dwg_backend(logger_=self._log)

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def supports(self, source_format: SourceFormat) -> bool:
        return source_format is SourceFormat.DWG

    def detect_format(self, document: DocumentBytes | None = None) -> SourceFormat:
        document = self._require_document(document)
        if not looks_like_dwg(document.content, document.filename):
            self._log.warning(
                "detect_format.not_dwg",
                extra=self._log_extra(pid=document.pid, source_filename=document.filename),
            )
            raise UnsupportedFormatError(
                f"pid={document.pid!r} does not look like DWG/DXF "
                f"(filename={document.filename!r})"
            )
        if not self._backend.can_parse(document):
            raise UnsupportedFormatError(
                f"backend={self._backend.name!r} cannot parse pid={document.pid!r}"
            )
        self._log.info(
            "detect_format.dwg",
            extra=self._log_extra(pid=document.pid, backend=self._backend.name),
        )
        return SourceFormat.DWG

    def extract(self, document: DocumentBytes) -> DwgExtraction:
        self._log.info(
            "extract.start",
            extra=self._log_extra(pid=document.pid, backend=self._backend.name),
        )
        self.detect_format(document)
        try:
            extraction = self._backend.parse(document)
        except NotImplementedError:
            # Preserve NotImplementedError for stub-raise mode (explicit signal).
            raise
        except ExtractionError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._log.exception("extract.failed", extra=self._log_extra(pid=document.pid))
            raise ExtractionError(
                f"DWG extraction failed for pid={document.pid!r}: {exc}"
            ) from exc

        if extraction.checksum_sha256 is None:
            extraction.checksum_sha256 = hashlib.sha256(document.content).hexdigest()
        self._log.info(
            "extract.done",
            extra=self._log_extra(
                pid=document.pid,
                spaces=len(extraction.spaces),
                stub=extraction.stub,
                backend=extraction.backend_name,
            ),
        )
        return extraction

    def to_canonical(self, document: DocumentBytes) -> CanonicalDocument:
        extraction = self.extract(document)
        pages = self._spaces_to_pages(extraction)
        notes = [
            f"dwg_backend={extraction.backend_name}",
            f"stub={extraction.stub}",
        ]
        if extraction.dxf_version:
            notes.append(f"dxf_version={extraction.dxf_version}")

        canonical = CanonicalDocument(
            revision=RevisionInfo(
                pid=document.pid,
                revision_label=document.revision_label,
                filename=document.filename,
                content_type=document.content_type or "application/acad",
                checksum_sha256=extraction.checksum_sha256,
                source_uri=(document.extra or {}).get("path"),
                extra={"layers": extraction.layers},
            ),
            source_format=SourceFormat.DWG,
            metadata=DocumentMetadata(
                page_count=len(pages),
                stub=extraction.stub,
                sheet_labels=[s.name for s in extraction.spaces],
                extraction_notes=notes,
                extra=dict(extraction.metadata),
            ),
            pages=pages,
            confidence=Confidence(
                value=0.0 if extraction.stub else 1.0,
                source=(
                    ConfidenceSource.INFERRED
                    if extraction.stub
                    else ConfidenceSource.NATIVE_EXTRACT
                ),
                notes=extraction.backend_name,
            ),
        )
        self._log.info(
            "to_canonical.done",
            extra=self._log_extra(
                pid=document.pid,
                pages=canonical.page_count(),
                text_blocks=canonical.text_block_count(),
                geometries=canonical.geometry_count(),
                stub=extraction.stub,
            ),
        )
        return canonical

    def _spaces_to_pages(self, extraction: DwgExtraction) -> list[Page]:
        pages: list[Page] = []
        for index, space in enumerate(extraction.spaces, start=1):
            # Re-id content so page-local ids stay unique in the canonical doc.
            text_blocks = [
                block.model_copy(update={"block_id": f"p{index}-{block.block_id}"})
                for block in space.text_blocks
            ]
            geometries = [
                geom.model_copy(update={"geometry_id": f"p{index}-{geom.geometry_id}"})
                for geom in space.geometries
            ]
            pages.append(
                Page(
                    page_number=index,
                    width=max(space.width, 1.0),
                    height=max(space.height, 1.0),
                    unit=CoordinateUnit.POINT,
                    text_blocks=text_blocks,
                    geometries=geometries,
                    confidence=Confidence(
                        value=0.0 if extraction.stub else 1.0,
                        source=(
                            ConfidenceSource.INFERRED
                            if extraction.stub
                            else ConfidenceSource.NATIVE_EXTRACT
                        ),
                    ),
                    metadata=PageMetadata(
                        sheet_label=space.name,
                        is_raster=False,
                        extra={"is_model_space": space.is_model, **space.attributes},
                    ),
                )
            )
        return pages


# Backward-compatible alias used in architecture docs.
DwgStubAdapter = DWGAdapter


def create_stub_dwg_adapter(store: DocumentStore, *, raise_on_parse: bool = False) -> DWGAdapter:
    """Convenience for tests / demos that want an explicit stub backend."""
    mode = "raise" if raise_on_parse else "stub_document"
    return DWGAdapter(store, backend=StubDwgBackend(mode=mode))
