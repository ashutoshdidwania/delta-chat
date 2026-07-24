"""Canonical document representation — format-agnostic intermediate model.

Downstream systems (delta engine, report, chat) depend only on these types.
Format adapters (PDF / OCR / DWG) are responsible for producing them.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Iterator

from pydantic import BaseModel, Field, model_validator

from delta_chat.domain.enums import ElementType, SourceFormat
from delta_chat.domain.geometry import BBox, CoordinateUnit, Geometry


class ConfidenceSource(str, Enum):
    """How a confidence score was obtained."""

    NATIVE_EXTRACT = "native_extract"
    OCR = "ocr"
    INFERRED = "inferred"
    USER_PROVIDED = "user_provided"
    UNKNOWN = "unknown"


class Confidence(BaseModel):
    """Explicit confidence signal attached to extracted content."""

    value: float = Field(ge=0.0, le=1.0)
    source: ConfidenceSource = ConfidenceSource.UNKNOWN
    notes: str | None = None


class TextRole(str, Enum):
    """Semantic role of a text block (adapter may leave as PLAIN)."""

    PLAIN = "plain"
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LABEL = "label"
    NOTE = "note"
    DIMENSION = "dimension"
    TABLE_CELL = "table_cell"
    CAPTION = "caption"
    OTHER = "other"


class TextBlock(BaseModel):
    """
    Contiguous text unit on a page with optional layout.

    Born-digital PDFs, OCR tokens (merged), and DWG text entities all map here.
    """

    block_id: str
    text: str
    bbox: BBox | None = None
    role: TextRole = TextRole.PLAIN
    element_type: ElementType = ElementType.TEXT
    reading_order: int | None = Field(default=None, ge=0)
    font_name: str | None = None
    font_size: float | None = None
    confidence: Confidence = Field(
        default_factory=lambda: Confidence(value=1.0, source=ConfidenceSource.NATIVE_EXTRACT)
    )
    attributes: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sync_role_element_type(self) -> TextBlock:
        """Keep element_type aligned with role when still at default TEXT."""
        role_map = {
            TextRole.NOTE: ElementType.NOTE,
            TextRole.DIMENSION: ElementType.DIMENSION,
            TextRole.TABLE_CELL: ElementType.TABLE_CELL,
        }
        if self.role in role_map and self.element_type == ElementType.TEXT:
            self.element_type = role_map[self.role]
        return self


class RevisionInfo(BaseModel):
    """Identity and provenance for a single document revision (one PID)."""

    pid: str
    revision_label: str | None = None
    revision_index: int | None = Field(default=None, ge=0)
    filename: str | None = None
    content_type: str | None = None
    checksum_sha256: str | None = None
    created_at: datetime | None = None
    author: str | None = None
    source_uri: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentMetadata(BaseModel):
    """Document-level metadata independent of source format."""

    title: str | None = None
    producer: str | None = None
    creator: str | None = None
    subject: str | None = None
    language: str | None = None
    page_count: int = Field(default=0, ge=0)
    sheet_labels: list[str] = Field(default_factory=list)
    stub: bool = False
    extraction_notes: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class PageMetadata(BaseModel):
    """Per-page metadata (sheet name, rotation, raster flags, …)."""

    sheet_label: str | None = None
    rotation_degrees: float = 0.0
    is_raster: bool = False
    dpi: float | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Page(BaseModel):
    """One page/sheet in the canonical document."""

    page_number: int = Field(ge=1)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    unit: CoordinateUnit = CoordinateUnit.POINT
    text_blocks: list[TextBlock] = Field(default_factory=list)
    geometries: list[Geometry] = Field(default_factory=list)
    confidence: Confidence = Field(
        default_factory=lambda: Confidence(value=1.0, source=ConfidenceSource.UNKNOWN)
    )
    metadata: PageMetadata = Field(default_factory=PageMetadata)

    def content_ids(self) -> list[str]:
        return [b.block_id for b in self.text_blocks] + [g.geometry_id for g in self.geometries]

    def iter_text(self) -> Iterator[TextBlock]:
        yield from self.text_blocks

    def iter_geometry(self) -> Iterator[Geometry]:
        yield from self.geometries


class DocumentBytes(BaseModel):
    """Resolved raw revision: PID handle → bytes + light metadata (ingest boundary)."""

    model_config = {"arbitrary_types_allowed": True}

    pid: str
    content: bytes
    filename: str | None = None
    content_type: str | None = None
    revision_label: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CanonicalDocument(BaseModel):
    """
    Format-agnostic intermediate representation.

    Every adapter (native PDF, scanned PDF, DWG, …) must produce this model.
    The delta engine and chat layer never depend on source-format types.
    """

    revision: RevisionInfo
    source_format: SourceFormat
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    pages: list[Page] = Field(default_factory=list)
    confidence: Confidence = Field(
        default_factory=lambda: Confidence(value=1.0, source=ConfidenceSource.UNKNOWN)
    )
    schema_version: str = "1.0.0"

    @property
    def pid(self) -> str:
        return self.revision.pid

    @property
    def revision_label(self) -> str | None:
        return self.revision.revision_label

    def page_count(self) -> int:
        return len(self.pages)

    def text_block_count(self) -> int:
        return sum(len(p.text_blocks) for p in self.pages)

    def geometry_count(self) -> int:
        return sum(len(p.geometries) for p in self.pages)

    def element_count(self) -> int:
        """Total content units (text blocks + geometries)."""
        return self.text_block_count() + self.geometry_count()

    def get_page(self, page_number: int) -> Page | None:
        for page in self.pages:
            if page.page_number == page_number:
                return page
        return None

    def find_text_block(self, block_id: str) -> TextBlock | None:
        for page in self.pages:
            for block in page.text_blocks:
                if block.block_id == block_id:
                    return block
        return None

    def find_geometry(self, geometry_id: str) -> Geometry | None:
        for page in self.pages:
            for geom in page.geometries:
                if geom.geometry_id == geometry_id:
                    return geom
        return None

    @model_validator(mode="after")
    def _sync_page_count(self) -> CanonicalDocument:
        if self.metadata.page_count == 0 and self.pages:
            self.metadata.page_count = len(self.pages)
        return self


# ---------------------------------------------------------------------------
# Backward-compatible alias used by early architecture sketches / delta types.
# Prefer TextBlock + Geometry going forward.
# ---------------------------------------------------------------------------


class DocumentElement(BaseModel):
    """
    Legacy flat content unit.

    Prefer TextBlock / Geometry. Retained so delta ports can reference a
    single id+type+text+bbox shape during the transition.
    """

    element_id: str
    element_type: ElementType
    text: str | None = None
    bbox: BBox | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @classmethod
    def from_text_block(cls, block: TextBlock) -> DocumentElement:
        return cls(
            element_id=block.block_id,
            element_type=block.element_type,
            text=block.text,
            bbox=block.bbox,
            attributes=dict(block.attributes),
            confidence=block.confidence.value,
        )

    @classmethod
    def from_geometry(cls, geometry: Geometry) -> DocumentElement:
        return cls(
            element_id=geometry.geometry_id,
            element_type=ElementType.GEOMETRY,
            text=None,
            bbox=geometry.bbox,
            attributes={**geometry.attributes, "kind": geometry.kind.value},
            confidence=geometry.confidence,
        )
