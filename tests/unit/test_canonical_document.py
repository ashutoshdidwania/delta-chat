"""Unit tests for the format-agnostic canonical document representation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from delta_chat.domain.document import (
    CanonicalDocument,
    Confidence,
    ConfidenceSource,
    DocumentElement,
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


def _bbox() -> BBox:
    return BBox(x0=10, y0=20, x1=110, y1=40, unit=CoordinateUnit.POINT, confidence=0.95)


def test_bbox_rejects_inverted_corners() -> None:
    with pytest.raises(ValidationError):
        BBox(x0=10, y0=10, x1=5, y1=20)


def test_bbox_iou_and_center() -> None:
    a = BBox(x0=0, y0=0, x1=10, y1=10)
    b = BBox(x0=5, y0=5, x1=15, y1=15)
    assert a.iou(b) == pytest.approx(25 / 175)
    assert a.center() == Point2D(x=5.0, y=5.0)


def test_text_block_role_maps_element_type() -> None:
    block = TextBlock(
        block_id="t1",
        text="NOTE: check valve",
        role=TextRole.NOTE,
        bbox=_bbox(),
        confidence=Confidence(value=0.8, source=ConfidenceSource.OCR),
    )
    assert block.element_type == ElementType.NOTE
    assert block.confidence.source == ConfidenceSource.OCR


def test_page_holds_text_and_geometry() -> None:
    page = Page(
        page_number=1,
        width=612,
        height=792,
        text_blocks=[
            TextBlock(block_id="tb-1", text="Pump P-101", bbox=_bbox(), reading_order=0),
        ],
        geometries=[
            Geometry(
                geometry_id="g-1",
                kind=GeometryKind.LINE,
                points=[Point2D(x=0, y=0), Point2D(x=50, y=50)],
                bbox=BBox(x0=0, y0=0, x1=50, y1=50),
                confidence=0.99,
                layer="0",
            )
        ],
        confidence=Confidence(value=0.9, source=ConfidenceSource.NATIVE_EXTRACT),
        metadata=PageMetadata(sheet_label="Sheet 1"),
    )
    assert page.content_ids() == ["tb-1", "g-1"]
    assert list(page.iter_text())[0].text == "Pump P-101"


def test_canonical_document_is_format_agnostic() -> None:
    doc = CanonicalDocument(
        revision=RevisionInfo(
            pid="pid-rev-b",
            revision_label="B",
            revision_index=2,
            filename="drawing-revB.pdf",
            checksum_sha256="abc123",
        ),
        source_format=SourceFormat.NATIVE_PDF,
        metadata=DocumentMetadata(title="Lift Gas Compressor", page_count=0),
        pages=[
            Page(
                page_number=1,
                width=612,
                height=792,
                text_blocks=[TextBlock(block_id="tb-1", text="Rev B")],
            )
        ],
        confidence=Confidence(value=1.0, source=ConfidenceSource.NATIVE_EXTRACT),
    )
    assert doc.pid == "pid-rev-b"
    assert doc.revision_label == "B"
    assert doc.metadata.page_count == 1  # synced from pages
    assert doc.text_block_count() == 1
    assert doc.geometry_count() == 0
    assert doc.element_count() == 1
    assert doc.find_text_block("tb-1") is not None
    assert doc.get_page(2) is None


def test_scanned_and_dwg_use_same_model() -> None:
    scanned = CanonicalDocument(
        revision=RevisionInfo(pid="scan-1"),
        source_format=SourceFormat.SCANNED_PDF,
        pages=[
            Page(
                page_number=1,
                width=2550,
                height=3300,
                unit=CoordinateUnit.PIXEL,
                text_blocks=[
                    TextBlock(
                        block_id="ocr-1",
                        text="VALVE",
                        confidence=Confidence(value=0.72, source=ConfidenceSource.OCR),
                    )
                ],
                metadata=PageMetadata(is_raster=True, dpi=300),
            )
        ],
    )
    dwg = CanonicalDocument(
        revision=RevisionInfo(pid="dwg-1", revision_label="A"),
        source_format=SourceFormat.DWG,
        metadata=DocumentMetadata(stub=True, extraction_notes=["adapter stub"]),
        pages=[],
        confidence=Confidence(value=0.0, source=ConfidenceSource.INFERRED, notes="stub"),
    )
    assert isinstance(scanned, CanonicalDocument)
    assert isinstance(dwg, CanonicalDocument)
    assert dwg.metadata.stub is True


def test_document_element_adapters() -> None:
    block = TextBlock(block_id="tb-1", text="hello", bbox=_bbox())
    geom = Geometry(geometry_id="g-1", kind=GeometryKind.CIRCLE, radius=5.0, confidence=0.5)
    assert DocumentElement.from_text_block(block).element_id == "tb-1"
    assert DocumentElement.from_geometry(geom).element_type == ElementType.GEOMETRY
