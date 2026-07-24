"""Native PDF adapter — born-digital PDFs with an extractable text layer.

Stack
-----
* **PyMuPDF (fitz)** — open/validate PDF, page geometry, document metadata,
  vector drawings → ``Geometry``, text-layer presence checks.
* **pdfplumber** — word-level text with bounding boxes → ``TextBlock``.

Scanned / raster-only PDFs are rejected; use ``ScannedPdfAdapter`` later.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import fitz  # PyMuPDF
import pdfplumber
from pdfplumber.page import Page as PlumberPage

from delta_chat.adapters.ingest.base import BaseFormatAdapter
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
    TextBlock,
    TextRole,
)
from delta_chat.domain.enums import ElementType, SourceFormat
from delta_chat.domain.geometry import (
    BBox,
    CoordinateUnit,
    Geometry,
    GeometryKind,
    Point2D,
)
from delta_chat.ports.ingest import DocumentStore

logger = logging.getLogger(__name__)

_PDF_MAGIC = b"%PDF"
# Minimum characters across sampled pages to treat a PDF as "native".
_MIN_NATIVE_TEXT_CHARS = 20
_LINE_Y_TOLERANCE = 3.0


@dataclass
class _RawWord:
    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    font_name: str | None = None
    font_size: float | None = None


@dataclass
class _ExtractedPage:
    page_number: int
    width: float
    height: float
    words: list[_RawWord] = field(default_factory=list)
    drawings: list[dict[str, Any]] = field(default_factory=list)
    is_raster_heavy: bool = False


@dataclass
class NativePdfExtraction:
    """Intermediate payload produced by ``NativePDFAdapter.extract``."""

    pid: str
    page_count: int
    metadata: dict[str, Any]
    pages: list[_ExtractedPage]
    text_char_count: int
    checksum_sha256: str


class NativePDFAdapter(BaseFormatAdapter[NativePdfExtraction]):
    """Format adapter for native (text-layer) PDFs only."""

    def __init__(
        self,
        store: DocumentStore,
        *,
        min_text_chars: int = _MIN_NATIVE_TEXT_CHARS,
        extract_drawings: bool = True,
        max_drawings_per_page: int = 500,
        logger_: logging.Logger | None = None,
    ) -> None:
        super().__init__(store, logger_=logger_ or logger)
        self._min_text_chars = min_text_chars
        self._extract_drawings = extract_drawings
        self._max_drawings_per_page = max_drawings_per_page

    def supports(self, source_format: SourceFormat) -> bool:
        return source_format is SourceFormat.NATIVE_PDF

    def detect_format(self, document: DocumentBytes | None = None) -> SourceFormat:
        document = self._require_document(document)
        self._log.debug("detect_format.start", extra=self._log_extra(pid=document.pid))

        if not document.content.startswith(_PDF_MAGIC):
            self._log.warning(
                "detect_format.not_pdf",
                extra=self._log_extra(pid=document.pid),
            )
            raise UnsupportedFormatError(
                f"pid={document.pid!r} is not a PDF (missing %PDF header)"
            )

        char_count = self._count_text_chars(document.content)
        if char_count < self._min_text_chars:
            self._log.warning(
                "detect_format.no_text_layer",
                extra=self._log_extra(pid=document.pid, text_chars=char_count),
            )
            raise UnsupportedFormatError(
                f"pid={document.pid!r} has insufficient extractable text "
                f"({char_count} < {self._min_text_chars}); not a native PDF for this adapter"
            )

        self._log.info(
            "detect_format.native_pdf",
            extra=self._log_extra(pid=document.pid, text_chars=char_count),
        )
        return SourceFormat.NATIVE_PDF

    def extract(self, document: DocumentBytes) -> NativePdfExtraction:
        self._log.info(
            "extract.start",
            extra=self._log_extra(pid=document.pid, bytes=len(document.content)),
        )
        # Guard: native only
        self.detect_format(document)

        try:
            meta, page_sizes, drawings = self._extract_with_pymupdf(document.content)
            plumber_pages = self._extract_words_with_pdfplumber(document.content)
        except UnsupportedFormatError:
            raise
        except Exception as exc:  # noqa: BLE001 — wrap library failures
            self._log.exception("extract.failed", extra=self._log_extra(pid=document.pid))
            raise ExtractionError(f"Native PDF extraction failed for pid={document.pid!r}: {exc}") from exc

        if len(plumber_pages) != len(page_sizes):
            self._log.warning(
                "extract.page_count_mismatch",
                extra=self._log_extra(
                    pid=document.pid,
                    pymupdf_pages=len(page_sizes),
                    pdfplumber_pages=len(plumber_pages),
                ),
            )

        pages: list[_ExtractedPage] = []
        text_chars = 0
        page_count = max(len(page_sizes), len(plumber_pages))
        for idx in range(page_count):
            width, height = page_sizes[idx] if idx < len(page_sizes) else (612.0, 792.0)
            words = plumber_pages[idx] if idx < len(plumber_pages) else []
            page_drawings = drawings[idx] if idx < len(drawings) else []
            text_chars += sum(len(w.text) for w in words)
            pages.append(
                _ExtractedPage(
                    page_number=idx + 1,
                    width=width,
                    height=height,
                    words=words,
                    drawings=page_drawings if self._extract_drawings else [],
                )
            )

        extraction = NativePdfExtraction(
            pid=document.pid,
            page_count=len(pages),
            metadata=meta,
            pages=pages,
            text_char_count=text_chars,
            checksum_sha256=hashlib.sha256(document.content).hexdigest(),
        )
        self._log.info(
            "extract.done",
            extra=self._log_extra(
                pid=document.pid,
                pages=extraction.page_count,
                text_chars=extraction.text_char_count,
                drawings=sum(len(p.drawings) for p in pages),
            ),
        )
        return extraction

    def to_canonical(self, document: DocumentBytes) -> CanonicalDocument:
        extraction = self.extract(document)
        pages = [self._to_page(p) for p in extraction.pages]
        meta = extraction.metadata
        revision = RevisionInfo(
            pid=document.pid,
            revision_label=document.revision_label,
            filename=document.filename,
            content_type=document.content_type or "application/pdf",
            checksum_sha256=extraction.checksum_sha256,
            author=meta.get("author") or None,
            source_uri=(document.extra or {}).get("path"),
            extra={"producer": meta.get("producer"), "creator": meta.get("creator")},
        )
        canonical = CanonicalDocument(
            revision=revision,
            source_format=SourceFormat.NATIVE_PDF,
            metadata=DocumentMetadata(
                title=meta.get("title") or None,
                producer=meta.get("producer") or None,
                creator=meta.get("creator") or None,
                subject=meta.get("subject") or None,
                page_count=len(pages),
                extraction_notes=[
                    "extracted_with=pymupdf+pdfplumber",
                    f"text_chars={extraction.text_char_count}",
                ],
            ),
            pages=pages,
            confidence=Confidence(value=1.0, source=ConfidenceSource.NATIVE_EXTRACT),
        )
        self._log.info(
            "to_canonical.done",
            extra=self._log_extra(
                pid=document.pid,
                pages=canonical.page_count(),
                text_blocks=canonical.text_block_count(),
                geometries=canonical.geometry_count(),
            ),
        )
        return canonical

    # ------------------------------------------------------------------
    # PyMuPDF helpers
    # ------------------------------------------------------------------

    def _count_text_chars(self, content: bytes) -> int:
        with fitz.open(stream=content, filetype="pdf") as doc:
            total = 0
            for page in doc:
                total += len(page.get_text("text") or "")
                if total >= self._min_text_chars:
                    break
            return total

    def _extract_with_pymupdf(
        self,
        content: bytes,
    ) -> tuple[dict[str, Any], list[tuple[float, float]], list[list[dict[str, Any]]]]:
        with fitz.open(stream=content, filetype="pdf") as doc:
            meta = {k: (v or "").strip() for k, v in (doc.metadata or {}).items()}
            sizes: list[tuple[float, float]] = []
            drawings: list[list[dict[str, Any]]] = []
            for page in doc:
                rect = page.rect
                sizes.append((float(rect.width), float(rect.height)))
                if self._extract_drawings:
                    drawings.append(list(page.get_drawings()))
                else:
                    drawings.append([])
            return meta, sizes, drawings

    # ------------------------------------------------------------------
    # pdfplumber helpers
    # ------------------------------------------------------------------

    def _extract_words_with_pdfplumber(self, content: bytes) -> list[list[_RawWord]]:
        pages_out: list[list[_RawWord]] = []
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                pages_out.append(self._words_from_plumber_page(page))
        return pages_out

    def _words_from_plumber_page(self, page: PlumberPage) -> list[_RawWord]:
        try:
            raw_words = page.extract_words(
                use_text_flow=True,
                keep_blank_chars=False,
                extra_attrs=["fontname", "size"],
            ) or []
        except Exception:  # noqa: BLE001 — older pdfplumber builds may reject extra_attrs
            self._log.debug("extract_words.extra_attrs_unsupported", extra=self._log_extra())
            raw_words = page.extract_words(use_text_flow=True, keep_blank_chars=False) or []
        words: list[_RawWord] = []
        for w in raw_words:
            text = (w.get("text") or "").strip()
            if not text:
                continue
            words.append(
                _RawWord(
                    text=text,
                    x0=float(w["x0"]),
                    top=float(w["top"]),
                    x1=float(w["x1"]),
                    bottom=float(w["bottom"]),
                    font_name=w.get("fontname"),
                    font_size=float(w["size"]) if w.get("size") is not None else None,
                )
            )
        return words

    # ------------------------------------------------------------------
    # Canonical mapping
    # ------------------------------------------------------------------

    def _to_page(self, extracted: _ExtractedPage) -> Page:
        text_blocks = self._words_to_text_blocks(extracted.page_number, extracted.words)
        geometries = self._drawings_to_geometries(extracted.page_number, extracted.drawings)
        return Page(
            page_number=extracted.page_number,
            width=extracted.width,
            height=extracted.height,
            unit=CoordinateUnit.POINT,
            text_blocks=text_blocks,
            geometries=geometries,
            confidence=Confidence(value=1.0, source=ConfidenceSource.NATIVE_EXTRACT),
            metadata=PageMetadata(is_raster=False),
        )

    def _words_to_text_blocks(self, page_number: int, words: list[_RawWord]) -> list[TextBlock]:
        """Group words into line-level text blocks by vertical proximity."""
        if not words:
            return []

        sorted_words = sorted(words, key=lambda w: (round(w.top, 1), w.x0))
        lines: list[list[_RawWord]] = []
        current: list[_RawWord] = [sorted_words[0]]

        for word in sorted_words[1:]:
            anchor = current[0]
            if abs(word.top - anchor.top) <= _LINE_Y_TOLERANCE:
                current.append(word)
            else:
                lines.append(current)
                current = [word]
        lines.append(current)

        blocks: list[TextBlock] = []
        for order, line in enumerate(lines):
            line_sorted = sorted(line, key=lambda w: w.x0)
            text = " ".join(w.text for w in line_sorted)
            x0 = min(w.x0 for w in line_sorted)
            top = min(w.top for w in line_sorted)
            x1 = max(w.x1 for w in line_sorted)
            bottom = max(w.bottom for w in line_sorted)
            font_name = line_sorted[0].font_name
            font_size = line_sorted[0].font_size
            blocks.append(
                TextBlock(
                    block_id=f"p{page_number}-t{order}",
                    text=text,
                    bbox=BBox(
                        x0=x0,
                        y0=top,
                        x1=x1,
                        y1=bottom,
                        unit=CoordinateUnit.POINT,
                        confidence=1.0,
                    ),
                    role=_infer_text_role(text, font_size),
                    element_type=ElementType.TEXT,
                    reading_order=order,
                    font_name=font_name,
                    font_size=font_size,
                    confidence=Confidence(value=1.0, source=ConfidenceSource.NATIVE_EXTRACT),
                    attributes={"word_count": len(line_sorted)},
                )
            )
        return blocks

    def _drawings_to_geometries(
        self,
        page_number: int,
        drawings: list[dict[str, Any]],
    ) -> list[Geometry]:
        if self._max_drawings_per_page >= 0 and len(drawings) > self._max_drawings_per_page:
            self._log.warning(
                "drawings.truncated",
                extra=self._log_extra(
                    page=page_number,
                    total=len(drawings),
                    kept=self._max_drawings_per_page,
                ),
            )
            drawings = drawings[: self._max_drawings_per_page]

        geometries: list[Geometry] = []
        for idx, drawing in enumerate(drawings):
            rect = drawing.get("rect")
            bbox = None
            if rect is not None and len(rect) >= 4:
                x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
                # Normalize inverted rects from path bounds
                if x1 < x0:
                    x0, x1 = x1, x0
                if y1 < y0:
                    y0, y1 = y1, y0
                bbox = BBox(x0=x0, y0=y0, x1=x1, y1=y1, unit=CoordinateUnit.POINT)

            points: list[Point2D] = []
            for item in drawing.get("items") or []:
                # items are tuples like ("l", p1, p2) / ("c", ...) / ("re", rect)
                for part in item[1:]:
                    if hasattr(part, "x") and hasattr(part, "y"):
                        points.append(Point2D(x=float(part.x), y=float(part.y)))

            kind = _drawing_kind(drawing, points)
            geometries.append(
                Geometry(
                    geometry_id=f"p{page_number}-g{idx}",
                    kind=kind,
                    bbox=bbox,
                    points=points[:64],  # cap path verbosity in canonical form
                    layer=str(drawing.get("layer")) if drawing.get("layer") is not None else None,
                    stroke_width=float(drawing["width"]) if drawing.get("width") is not None else None,
                    closed=bool(drawing.get("closePath") or drawing.get("type") == "f"),
                    confidence=1.0,
                    attributes={
                        "fill": drawing.get("fill"),
                        "stroke": drawing.get("color"),
                        "type": drawing.get("type"),
                    },
                )
            )
        return geometries


def _infer_text_role(text: str, font_size: float | None) -> TextRole:
    upper = text.strip()
    if re.match(r"(?i)^(note|n\.b\.|warning|caution)\b", upper):
        return TextRole.NOTE
    if re.search(r"\d+(\.\d+)?\s*(mm|cm|in|\"|°|deg)\b", upper, re.I):
        return TextRole.DIMENSION
    if font_size is not None and font_size >= 16:
        return TextRole.HEADING
    return TextRole.PLAIN


def _drawing_kind(drawing: dict[str, Any], points: list[Point2D]) -> GeometryKind:
    dtype = (drawing.get("type") or "").lower()
    if dtype in {"re", "rect"}:
        return GeometryKind.RECTANGLE
    items = drawing.get("items") or []
    ops = {item[0] for item in items if item}
    if ops <= {"l"} and len(points) == 2:
        return GeometryKind.LINE
    if "c" in ops:
        return GeometryKind.PATH
    if len(points) > 2:
        return GeometryKind.POLYLINE if not drawing.get("closePath") else GeometryKind.POLYGON
    return GeometryKind.OTHER
