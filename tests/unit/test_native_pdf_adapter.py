"""Unit tests for BaseFormatAdapter + NativePDFAdapter."""

from __future__ import annotations

import logging
from pathlib import Path

import fitz
import pytest

from delta_chat.adapters.ingest.base import BaseFormatAdapter
from delta_chat.adapters.ingest.exceptions import (
    DocumentNotFoundError,
    UnsupportedFormatError,
)
from delta_chat.adapters.ingest.native_pdf import NativePDFAdapter
from delta_chat.adapters.storage.filesystem import FilesystemDocumentStore
from delta_chat.domain.document import CanonicalDocument, DocumentBytes
from delta_chat.domain.enums import SourceFormat


def _make_text_pdf(path: Path, text: str = "Pump P-101\nNOTE: Check valve clearance 12 mm") -> Path:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 72), text, fontsize=12)
    # Simple vector line so geometry extraction has something to map
    shape = page.new_shape()
    shape.draw_line(fitz.Point(72, 120), fitz.Point(200, 120))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    doc.save(path)
    doc.close()
    return path


def _make_empty_text_pdf(path: Path) -> Path:
    """PDF with a blank page (no text layer content)."""
    doc = fitz.open()
    doc.new_page(width=612, height=792)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def pdf_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def native_pdf(pdf_dir: Path) -> Path:
    return _make_text_pdf(pdf_dir / "rev-a.pdf")


@pytest.fixture
def store(pdf_dir: Path, native_pdf: Path) -> FilesystemDocumentStore:
    return FilesystemDocumentStore(
        root=pdf_dir,
        registry={"pid-rev-a": native_pdf},
    )


@pytest.fixture
def adapter(store: FilesystemDocumentStore) -> NativePDFAdapter:
    return NativePDFAdapter(store, logger_=logging.getLogger("test.native_pdf"))


def test_load_document_resolves_pid(adapter: NativePDFAdapter) -> None:
    doc = adapter.load_document("pid-rev-a")
    assert doc.pid == "pid-rev-a"
    assert doc.content.startswith(b"%PDF")
    assert doc.filename == "rev-a.pdf"


def test_load_document_missing_pid(adapter: NativePDFAdapter) -> None:
    with pytest.raises(DocumentNotFoundError):
        adapter.load_document("does-not-exist")


def test_detect_format_native(adapter: NativePDFAdapter, store: FilesystemDocumentStore) -> None:
    document = store.resolve("pid-rev-a")
    assert adapter.detect_format(document) is SourceFormat.NATIVE_PDF


def test_detect_format_rejects_non_pdf(adapter: NativePDFAdapter) -> None:
    document = DocumentBytes(pid="x", content=b"not-a-pdf")
    with pytest.raises(UnsupportedFormatError, match="not a PDF"):
        adapter.detect_format(document)


def test_detect_format_rejects_empty_text_layer(
    pdf_dir: Path,
    adapter: NativePDFAdapter,
) -> None:
    blank = _make_empty_text_pdf(pdf_dir / "blank.pdf")
    document = DocumentBytes(pid="blank", content=blank.read_bytes(), filename="blank.pdf")
    with pytest.raises(UnsupportedFormatError, match="insufficient extractable text"):
        adapter.detect_format(document)


def test_extract_and_to_canonical(adapter: NativePDFAdapter, store: FilesystemDocumentStore) -> None:
    document = store.resolve("pid-rev-a")
    extracted = adapter.extract(document)
    assert extracted.page_count == 1
    assert extracted.text_char_count > 0
    assert extracted.pages[0].words

    canonical = adapter.to_canonical(document)
    assert isinstance(canonical, CanonicalDocument)
    assert canonical.source_format is SourceFormat.NATIVE_PDF
    assert canonical.pid == "pid-rev-a"
    assert canonical.page_count() == 1
    assert canonical.text_block_count() >= 1
    texts = " ".join(b.text for b in canonical.pages[0].text_blocks)
    assert "Pump" in texts or "P-101" in texts
    assert canonical.pages[0].text_blocks[0].bbox is not None
    assert canonical.confidence.source.value == "native_extract"
    # Drawings optional but expected for our fixture line
    assert canonical.geometry_count() >= 1


def test_ingest_template_method(adapter: NativePDFAdapter) -> None:
    canonical = adapter.ingest("pid-rev-a")
    assert canonical.revision.checksum_sha256
    assert canonical.metadata.page_count == 1


def test_supports_only_native_pdf(adapter: NativePDFAdapter) -> None:
    assert adapter.supports(SourceFormat.NATIVE_PDF) is True
    assert adapter.supports(SourceFormat.SCANNED_PDF) is False
    assert adapter.supports(SourceFormat.DWG) is False


def test_base_adapter_is_abstract(store: FilesystemDocumentStore) -> None:
    with pytest.raises(TypeError):
        BaseFormatAdapter(store)  # type: ignore[abstract]


def test_filesystem_store_extension_fallback(pdf_dir: Path, native_pdf: Path) -> None:
    # Register via root/{pid}.pdf convention
    target = pdf_dir / "conv.pdf"
    target.write_bytes(native_pdf.read_bytes())
    store = FilesystemDocumentStore(root=pdf_dir)
    # rename pattern: pid "conv" → conv.pdf
    doc = store.resolve("conv")
    assert doc.filename == "conv.pdf"
