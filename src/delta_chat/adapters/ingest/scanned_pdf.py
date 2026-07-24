"""Scanned PDF adapter — OCR + layout → CanonicalDocument.

Pipeline
--------
1. ``detect_format`` — PDF with insufficient native text layer
2. Prefer **OCRmyPDF** (if available) to produce a searchable PDF
3. Render pages (PyMuPDF) → **LayoutParser** (or heuristic) for regions
4. **Tesseract** ``image_to_data`` for word boxes + confidence (preferred for scores)
5. Assign OCR tokens into layout regions → ``TextBlock``s with confidences
6. Retry with exponential backoff around OCR / layout stages

Native text-layer PDFs should use ``NativePDFAdapter`` instead.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

import fitz

from delta_chat.adapters.ingest.base import BaseFormatAdapter
from delta_chat.adapters.ingest.exceptions import ExtractionError, UnsupportedFormatError
from delta_chat.adapters.ocr.layout import (
    HeuristicLayoutAnalyzer,
    build_layout_analyzer,
)
from delta_chat.adapters.ocr.ocrmypdf_engine import OcrmypdfEngine, OcrmypdfNotAvailableError
from delta_chat.adapters.ocr.retry import RetryExhaustedError, with_retries
from delta_chat.adapters.ocr.tesseract_engine import TesseractOCREngine
from delta_chat.domain.document import (
    CanonicalDocument,
    Confidence,
    ConfidenceSource,
    DocumentBytes,
    DocumentMetadata,
    Page,
    PageMetadata,
    RevisionInfo,
    TextBlock,
    TextRole,
)
from delta_chat.domain.enums import ElementType, SourceFormat
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.domain.ocr import OCRToken
from delta_chat.ports.ingest import DocumentStore
from delta_chat.ports.layout import LayoutAnalyzer, LayoutBlock, LayoutBlockType
from delta_chat.ports.ocr import OCREngine

logger = logging.getLogger(__name__)

_PDF_MAGIC = b"%PDF"
_MAX_NATIVE_TEXT_CHARS = 20  # at/below → treat as scanned
_DEFAULT_RENDER_DPI = 200


@dataclass
class _ScannedPageExtract:
    page_number: int
    width: float
    height: float
    unit: CoordinateUnit
    tokens: list[OCRToken] = field(default_factory=list)
    layout_blocks: list[LayoutBlock] = field(default_factory=list)
    mean_confidence: float = 0.0
    ocr_backend: str = "unknown"


@dataclass
class ScannedPdfExtraction:
    pid: str
    page_count: int
    pages: list[_ScannedPageExtract]
    checksum_sha256: str
    used_ocrmypdf: bool
    ocr_backend: str
    metadata: dict[str, Any] = field(default_factory=dict)


class ScannedPDFAdapter(BaseFormatAdapter[ScannedPdfExtraction]):
    """Format adapter for scanned / raster PDFs (OCR path)."""

    def __init__(
        self,
        store: DocumentStore,
        *,
        ocr_engine: OCREngine | None = None,
        ocrmypdf_engine: OcrmypdfEngine | None = None,
        layout_analyzer: LayoutAnalyzer | None = None,
        max_native_text_chars: int = _MAX_NATIVE_TEXT_CHARS,
        render_dpi: int = _DEFAULT_RENDER_DPI,
        max_attempts: int = 3,
        prefer_ocrmypdf: bool = True,
        logger_: logging.Logger | None = None,
    ) -> None:
        super().__init__(store, logger_=logger_ or logger)
        self._max_native_text_chars = max_native_text_chars
        self._render_dpi = render_dpi
        self._max_attempts = max_attempts
        self._prefer_ocrmypdf = prefer_ocrmypdf
        self._ocr = ocr_engine or TesseractOCREngine(
            max_attempts=max_attempts,
            logger_=self._log,
        )
        self._ocrmypdf = ocrmypdf_engine or OcrmypdfEngine(
            max_attempts=max_attempts,
            logger_=self._log,
        )
        self._layout = layout_analyzer or build_layout_analyzer(logger_=self._log)

    def supports(self, source_format: SourceFormat) -> bool:
        return source_format is SourceFormat.SCANNED_PDF

    def detect_format(self, document: DocumentBytes | None = None) -> SourceFormat:
        document = self._require_document(document)
        if not document.content.startswith(_PDF_MAGIC):
            raise UnsupportedFormatError(
                f"pid={document.pid!r} is not a PDF (missing %PDF header)"
            )

        char_count = self._count_native_text_chars(document.content)
        if char_count > self._max_native_text_chars:
            self._log.warning(
                "detect_format.looks_native",
                extra=self._log_extra(pid=document.pid, text_chars=char_count),
            )
            raise UnsupportedFormatError(
                f"pid={document.pid!r} has a substantial text layer "
                f"({char_count} chars); use NativePDFAdapter instead"
            )

        self._log.info(
            "detect_format.scanned_pdf",
            extra=self._log_extra(pid=document.pid, text_chars=char_count),
        )
        return SourceFormat.SCANNED_PDF

    def extract(self, document: DocumentBytes) -> ScannedPdfExtraction:
        self._log.info(
            "extract.start",
            extra=self._log_extra(pid=document.pid, bytes=len(document.content)),
        )
        self.detect_format(document)

        try:
            working_pdf, used_ocrmypdf = self._maybe_ocrmypdf(document.content)
            pages = self._extract_pages(working_pdf)
        except UnsupportedFormatError:
            raise
        except RetryExhaustedError as exc:
            self._log.exception("extract.retry_exhausted", extra=self._log_extra(pid=document.pid))
            raise ExtractionError(str(exc)) from exc
        except (TesseractNotAvailableError, OcrmypdfNotAvailableError) as exc:
            raise ExtractionError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            self._log.exception("extract.failed", extra=self._log_extra(pid=document.pid))
            raise ExtractionError(
                f"Scanned PDF extraction failed for pid={document.pid!r}: {exc}"
            ) from exc

        backend = pages[0].ocr_backend if pages else "none"
        extraction = ScannedPdfExtraction(
            pid=document.pid,
            page_count=len(pages),
            pages=pages,
            checksum_sha256=hashlib.sha256(document.content).hexdigest(),
            used_ocrmypdf=used_ocrmypdf,
            ocr_backend=backend,
            metadata={"render_dpi": self._render_dpi},
        )
        self._log.info(
            "extract.done",
            extra=self._log_extra(
                pid=document.pid,
                pages=extraction.page_count,
                used_ocrmypdf=used_ocrmypdf,
                ocr_backend=backend,
            ),
        )
        return extraction

    def to_canonical(self, document: DocumentBytes) -> CanonicalDocument:
        extraction = self.extract(document)
        pages = [self._to_page(p) for p in extraction.pages]
        page_confs = [p.mean_confidence for p in extraction.pages if p.tokens]
        doc_conf = sum(page_confs) / len(page_confs) if page_confs else 0.0

        canonical = CanonicalDocument(
            revision=RevisionInfo(
                pid=document.pid,
                revision_label=document.revision_label,
                filename=document.filename,
                content_type=document.content_type or "application/pdf",
                checksum_sha256=extraction.checksum_sha256,
                source_uri=(document.extra or {}).get("path"),
            ),
            source_format=SourceFormat.SCANNED_PDF,
            metadata=DocumentMetadata(
                page_count=len(pages),
                extraction_notes=[
                    f"ocr_backend={extraction.ocr_backend}",
                    f"used_ocrmypdf={extraction.used_ocrmypdf}",
                    f"render_dpi={self._render_dpi}",
                ],
            ),
            pages=pages,
            confidence=Confidence(
                value=round(doc_conf, 4),
                source=ConfidenceSource.OCR,
                notes=extraction.ocr_backend,
            ),
        )
        self._log.info(
            "to_canonical.done",
            extra=self._log_extra(
                pid=document.pid,
                pages=canonical.page_count(),
                text_blocks=canonical.text_block_count(),
                confidence=canonical.confidence.value,
            ),
        )
        return canonical

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _count_native_text_chars(self, content: bytes) -> int:
        with fitz.open(stream=content, filetype="pdf") as doc:
            total = 0
            for page in doc:
                total += len(page.get_text("text") or "")
                if total > self._max_native_text_chars:
                    break
            return total

    def _maybe_ocrmypdf(self, pdf_bytes: bytes) -> tuple[bytes, bool]:
        if not self._prefer_ocrmypdf:
            return pdf_bytes, False
        try:
            if not self._ocrmypdf.available:
                self._log.info("ocrmypdf.skip_unavailable", extra=self._log_extra())
                return pdf_bytes, False
            out = self._ocrmypdf.ocr_pdf(pdf_bytes)
            return out, True
        except OcrmypdfNotAvailableError:
            self._log.info("ocrmypdf.unavailable", extra=self._log_extra())
            return pdf_bytes, False
        except RetryExhaustedError as exc:
            self._log.warning(
                "ocrmypdf.failed_fallback_tesseract",
                extra=self._log_extra(error=str(exc)),
            )
            return pdf_bytes, False

    def _extract_pages(self, pdf_bytes: bytes) -> list[_ScannedPageExtract]:
        def _run() -> list[_ScannedPageExtract]:
            return self._extract_pages_once(pdf_bytes)

        return with_retries(
            "scanned_pdf.extract_pages",
            _run,
            max_attempts=self._max_attempts,
            base_delay_seconds=0.35,
            log=self._log,
        )

    def _extract_pages_once(self, pdf_bytes: bytes) -> list[_ScannedPageExtract]:
        results: list[_ScannedPageExtract] = []
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            for index, page in enumerate(doc):
                page_number = index + 1
                image_bytes, width, height = self._render_page(page)
                tokens = self._ocr_page(image_bytes, page_number=page_number)
                layout_blocks = self._layout_page(
                    image_bytes,
                    tokens=tokens,
                    page_number=page_number,
                )
                mean_conf = (
                    sum(t.confidence for t in tokens) / len(tokens) if tokens else 0.0
                )
                results.append(
                    _ScannedPageExtract(
                        page_number=page_number,
                        width=width,
                        height=height,
                        unit=CoordinateUnit.PIXEL,
                        tokens=tokens,
                        layout_blocks=layout_blocks,
                        mean_confidence=mean_conf,
                        ocr_backend=self._describe_backend(),
                    )
                )
        if not results:
            raise ExtractionError("PDF contains no pages")
        return results

    def _render_page(self, page: fitz.Page) -> tuple[bytes, float, float]:
        zoom = self._render_dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        return pixmap.tobytes("png"), float(pixmap.width), float(pixmap.height)

    def _ocr_page(self, image_bytes: bytes, *, page_number: int) -> list[OCRToken]:
        return self._ocr.recognize(image_bytes, page_number=page_number)

    def _layout_page(
        self,
        image_bytes: bytes,
        *,
        tokens: list[OCRToken],
        page_number: int,
    ) -> list[LayoutBlock]:
        fallback = getattr(self._layout, "_fallback", None)
        if isinstance(fallback, HeuristicLayoutAnalyzer):
            fallback.set_tokens(tokens)
        elif isinstance(self._layout, HeuristicLayoutAnalyzer):
            self._layout.set_tokens(tokens)

        blocks = self._layout.analyze(image_bytes, page_number=page_number)
        if not blocks and tokens:
            heuristic = HeuristicLayoutAnalyzer(logger_=self._log)
            blocks = heuristic.analyze_tokens(tokens, page_number=page_number)
        return blocks

    def _describe_backend(self) -> str:
        parts: list[str] = []
        if self._prefer_ocrmypdf and getattr(self._ocrmypdf, "available", False):
            parts.append("ocrmypdf")
        parts.append("tesseract")
        primary = getattr(self._layout, "_primary", None)
        if primary is not None:
            parts.append("layoutparser")
        else:
            parts.append("heuristic_layout")
        return "+".join(parts)

    def _to_page(self, extracted: _ScannedPageExtract) -> Page:
        text_blocks = self._tokens_to_text_blocks(extracted)
        return Page(
            page_number=extracted.page_number,
            width=extracted.width,
            height=extracted.height,
            unit=extracted.unit,
            text_blocks=text_blocks,
            geometries=[],
            confidence=Confidence(
                value=round(extracted.mean_confidence, 4),
                source=ConfidenceSource.OCR,
                notes=extracted.ocr_backend,
            ),
            metadata=PageMetadata(
                is_raster=True,
                dpi=float(self._render_dpi),
                extra={
                    "layout_blocks": len(extracted.layout_blocks),
                    "ocr_tokens": len(extracted.tokens),
                },
            ),
        )

    def _tokens_to_text_blocks(self, extracted: _ScannedPageExtract) -> list[TextBlock]:
        if not extracted.tokens:
            return []

        blocks: list[TextBlock] = []
        assigned: set[int] = set()

        for order, layout in enumerate(extracted.layout_blocks):
            members: list[OCRToken] = []
            for idx, token in enumerate(extracted.tokens):
                if idx in assigned:
                    continue
                if _token_in_layout(token, layout):
                    members.append(token)
                    assigned.add(idx)
            if not members:
                continue
            blocks.append(self._make_text_block(members, layout, order, extracted.page_number))

        orphans = [t for i, t in enumerate(extracted.tokens) if i not in assigned]
        if orphans:
            heuristic = HeuristicLayoutAnalyzer(logger_=self._log)
            for layout in heuristic.analyze_tokens(orphans, page_number=extracted.page_number):
                members = [t for t in orphans if _token_in_layout(t, layout)]
                if not members:
                    continue
                blocks.append(
                    self._make_text_block(
                        members,
                        layout,
                        len(blocks),
                        extracted.page_number,
                    )
                )

        blocks.sort(key=lambda b: (b.bbox.y0 if b.bbox else 0.0, b.bbox.x0 if b.bbox else 0.0))
        renumbered: list[TextBlock] = []
        for i, block in enumerate(blocks):
            renumbered.append(
                block.model_copy(update={"reading_order": i, "block_id": f"p{extracted.page_number}-t{i}"})
            )
        return renumbered

    def _make_text_block(
        self,
        tokens: list[OCRToken],
        layout: LayoutBlock,
        order: int,
        page_number: int,
    ) -> TextBlock:
        ordered = sorted(tokens, key=lambda t: (t.bbox.y0, t.bbox.x0))
        text = " ".join(t.text for t in ordered)
        conf = sum(t.confidence for t in ordered) / len(ordered)
        x0 = min(t.bbox.x0 for t in ordered)
        y0 = min(t.bbox.y0 for t in ordered)
        x1 = max(t.bbox.x1 for t in ordered)
        y1 = max(t.bbox.y1 for t in ordered)
        role = _role_from_layout(layout.block_type)
        return TextBlock(
            block_id=f"p{page_number}-t{order}",
            text=text,
            bbox=BBox(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                unit=CoordinateUnit.PIXEL,
                confidence=conf,
            ),
            role=role,
            element_type=ElementType.TEXT,
            reading_order=order,
            confidence=Confidence(
                value=round(conf, 4),
                source=ConfidenceSource.OCR,
                notes=f"layout={layout.block_type.value};layout_conf={layout.confidence:.3f}",
            ),
            attributes={
                "layout_block_id": layout.block_id,
                "layout_type": layout.block_type.value,
                "token_count": len(ordered),
            },
        )


def _token_in_layout(token: OCRToken, layout: LayoutBlock, *, min_iou: float = 0.05) -> bool:
    """Token belongs to layout if center is inside or IoU exceeds threshold."""
    cx = (token.bbox.x0 + token.bbox.x1) / 2.0
    cy = (token.bbox.y0 + token.bbox.y1) / 2.0
    inside = layout.bbox.x0 <= cx <= layout.bbox.x1 and layout.bbox.y0 <= cy <= layout.bbox.y1
    if inside:
        return True
    return token.bbox.iou(layout.bbox) >= min_iou


def _role_from_layout(block_type: LayoutBlockType) -> TextRole:
    mapping = {
        LayoutBlockType.TITLE: TextRole.TITLE,
        LayoutBlockType.HEADER: TextRole.HEADING,
        LayoutBlockType.TABLE: TextRole.TABLE_CELL,
        LayoutBlockType.LIST: TextRole.PLAIN,
        LayoutBlockType.FIGURE: TextRole.CAPTION,
        LayoutBlockType.FOOTER: TextRole.OTHER,
        LayoutBlockType.TEXT: TextRole.PARAGRAPH,
        LayoutBlockType.UNKNOWN: TextRole.PLAIN,
    }
    return mapping.get(block_type, TextRole.PLAIN)
