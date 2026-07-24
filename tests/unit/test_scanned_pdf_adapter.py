"""Unit tests for ScannedPDFAdapter, OCR retry, and layout helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import fitz
import pytest
from PIL import Image, ImageDraw

from delta_chat.adapters.ingest.exceptions import UnsupportedFormatError
from delta_chat.adapters.ingest.scanned_pdf import ScannedPDFAdapter
from delta_chat.adapters.ocr.layout import HeuristicLayoutAnalyzer, ResilientLayoutAnalyzer
from delta_chat.adapters.ocr.retry import RetryExhaustedError, with_retries
from delta_chat.adapters.storage.filesystem import FilesystemDocumentStore
from delta_chat.domain.document import CanonicalDocument
from delta_chat.domain.enums import SourceFormat
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.domain.ocr import OCRToken
from delta_chat.ports.layout import LayoutAnalyzer, LayoutBlock, LayoutBlockType
from delta_chat.ports.ocr import OCREngine


def _make_blank_scanned_pdf(path: Path) -> Path:
    """Image-only PDF with no text layer (simulates a scan)."""
    img = Image.new("RGB", (400, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 80), "VALVE V-101", fill=(0, 0, 0))
    png_bytes = _image_to_png_bytes(img)

    doc = fitz.open()
    page = doc.new_page(width=400, height=200)
    page.insert_image(page.rect, stream=png_bytes)
    doc.save(path)
    doc.close()
    return path


def _make_text_pdf(path: Path, text: str = "Native text layer content here") -> Path:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 72), text, fontsize=12)
    doc.save(path)
    doc.close()
    return path


def _image_to_png_bytes(image: Image.Image) -> bytes:
    import io

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class FakeOCREngine(OCREngine):
    def __init__(self, tokens: list[OCRToken] | None = None, *, fail_times: int = 0) -> None:
        self._tokens = tokens or []
        self._fail_times = fail_times
        self.calls = 0

    def recognize(self, image_bytes: bytes, *, page_number: int) -> list[OCRToken]:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise RuntimeError("transient OCR failure")
        return [
            OCRToken(
                text=t.text,
                bbox=t.bbox,
                confidence=t.confidence,
                page_number=page_number,
            )
            for t in self._tokens
        ]


class FakeOcrmypdf:
    def __init__(self, *, available: bool = True, fail_times: int = 0) -> None:
        self.available = available
        self.fail_times = fail_times
        self.calls = 0

    def ocr_pdf(self, pdf_bytes: bytes) -> bytes:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("ocrmypdf transient")
        # Return original bytes (already a PDF); pipeline continues with page OCR.
        return pdf_bytes


class FakeLayout(LayoutAnalyzer):
    def __init__(self, blocks: list[LayoutBlock] | None = None, *, fail: bool = False) -> None:
        self._blocks = blocks or []
        self._fail = fail
        self.calls = 0

    def analyze(self, image_bytes: bytes, *, page_number: int) -> list[LayoutBlock]:
        self.calls += 1
        if self._fail:
            raise RuntimeError("layout failed")
        return list(self._blocks)


def _sample_tokens() -> list[OCRToken]:
    return [
        OCRToken(
            text="VALVE",
            bbox=BBox(x0=20, y0=70, x1=90, y1=95, unit=CoordinateUnit.PIXEL, confidence=0.91),
            confidence=0.91,
            page_number=1,
        ),
        OCRToken(
            text="V-101",
            bbox=BBox(x0=95, y0=70, x1=160, y1=95, unit=CoordinateUnit.PIXEL, confidence=0.88),
            confidence=0.88,
            page_number=1,
        ),
    ]


@pytest.fixture
def scanned_pdf(tmp_path: Path) -> Path:
    return _make_blank_scanned_pdf(tmp_path / "scan.pdf")


@pytest.fixture
def store(tmp_path: Path, scanned_pdf: Path) -> FilesystemDocumentStore:
    return FilesystemDocumentStore(registry={"pid-scan": scanned_pdf})


def test_with_retries_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("delta_chat.adapters.ocr.retry.time.sleep", lambda s: sleeps.append(s))
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("boom")
        return "ok"

    assert with_retries("op", flaky, max_attempts=3, base_delay_seconds=0.01) == "ok"
    assert calls["n"] == 3
    assert len(sleeps) == 2


def test_with_retries_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("delta_chat.adapters.ocr.retry.time.sleep", lambda _s: None)

    with pytest.raises(RetryExhaustedError):
        with_retries("op", lambda: (_ for _ in ()).throw(RuntimeError("x")), max_attempts=2)


def test_detect_format_scanned(store: FilesystemDocumentStore) -> None:
    adapter = ScannedPDFAdapter(
        store,
        ocr_engine=FakeOCREngine(_sample_tokens()),
        ocrmypdf_engine=FakeOcrmypdf(available=False),  # type: ignore[arg-type]
        layout_analyzer=HeuristicLayoutAnalyzer(),
        prefer_ocrmypdf=False,
    )
    document = store.resolve("pid-scan")
    assert adapter.detect_format(document) is SourceFormat.SCANNED_PDF


def test_detect_format_rejects_native_text(tmp_path: Path) -> None:
    path = _make_text_pdf(tmp_path / "native.pdf")
    store = FilesystemDocumentStore(registry={"native": path})
    adapter = ScannedPDFAdapter(
        store,
        ocr_engine=FakeOCREngine(),
        ocrmypdf_engine=FakeOcrmypdf(available=False),  # type: ignore[arg-type]
        prefer_ocrmypdf=False,
    )
    with pytest.raises(UnsupportedFormatError, match="NativePDFAdapter"):
        adapter.detect_format(store.resolve("native"))


def test_to_canonical_with_bboxes_and_confidence(store: FilesystemDocumentStore) -> None:
    layout = FakeLayout(
        [
            LayoutBlock(
                block_id="p1-lp0",
                block_type=LayoutBlockType.TEXT,
                bbox=BBox(x0=10, y0=60, x1=180, y1=110, unit=CoordinateUnit.PIXEL, confidence=0.8),
                confidence=0.8,
            )
        ]
    )
    adapter = ScannedPDFAdapter(
        store,
        ocr_engine=FakeOCREngine(_sample_tokens()),
        ocrmypdf_engine=FakeOcrmypdf(available=False),  # type: ignore[arg-type]
        layout_analyzer=layout,
        prefer_ocrmypdf=False,
        logger_=logging.getLogger("test.scanned"),
    )
    canonical = adapter.ingest("pid-scan")
    assert isinstance(canonical, CanonicalDocument)
    assert canonical.source_format is SourceFormat.SCANNED_PDF
    assert canonical.text_block_count() >= 1
    block = canonical.pages[0].text_blocks[0]
    assert block.bbox is not None
    assert "VALVE" in block.text
    assert block.confidence.source.value == "ocr"
    assert 0.0 < block.confidence.value <= 1.0
    assert canonical.pages[0].metadata.is_raster is True
    assert canonical.confidence.source.value == "ocr"


def test_prefers_ocrmypdf_when_available(store: FilesystemDocumentStore) -> None:
    ocr_pdf = FakeOcrmypdf(available=True)
    adapter = ScannedPDFAdapter(
        store,
        ocr_engine=FakeOCREngine(_sample_tokens()),
        ocrmypdf_engine=ocr_pdf,  # type: ignore[arg-type]
        layout_analyzer=HeuristicLayoutAnalyzer(),
        prefer_ocrmypdf=True,
    )
    adapter.to_canonical(store.resolve("pid-scan"))
    assert ocr_pdf.calls == 1


def test_ocrmypdf_failure_falls_back_to_tesseract(
    store: FilesystemDocumentStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("delta_chat.adapters.ocr.retry.time.sleep", lambda _s: None)

    class AlwaysFailOcrmypdf:
        available = True

        def ocr_pdf(self, pdf_bytes: bytes) -> bytes:
            # Exhaust retries inside OcrmypdfEngine-like path: adapter catches RetryExhaustedError
            # from with_retries if we raise via a real OcrmypdfEngine — simulate exhausted by raising
            # RetryExhaustedError directly.
            raise RetryExhaustedError("ocrmypdf.ocr_pdf", 3, RuntimeError("fail"))

    adapter = ScannedPDFAdapter(
        store,
        ocr_engine=FakeOCREngine(_sample_tokens()),
        ocrmypdf_engine=AlwaysFailOcrmypdf(),  # type: ignore[arg-type]
        layout_analyzer=HeuristicLayoutAnalyzer(),
        prefer_ocrmypdf=True,
        max_attempts=2,
    )
    canonical = adapter.to_canonical(store.resolve("pid-scan"))
    assert canonical.text_block_count() >= 1


def test_page_ocr_retry(store: FilesystemDocumentStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("delta_chat.adapters.ocr.retry.time.sleep", lambda _s: None)
    engine = FakeOCREngine(_sample_tokens(), fail_times=2)
    # Wrap so recognize itself retries? Adapter retries whole extract_pages.
    # Fail first full extract_pages pass by failing OCR twice across calls:
    # page render → OCR fails → extract_pages retries.
    adapter = ScannedPDFAdapter(
        store,
        ocr_engine=engine,
        ocrmypdf_engine=FakeOcrmypdf(available=False),  # type: ignore[arg-type]
        layout_analyzer=HeuristicLayoutAnalyzer(),
        prefer_ocrmypdf=False,
        max_attempts=3,
    )
    canonical = adapter.to_canonical(store.resolve("pid-scan"))
    assert canonical.text_block_count() >= 1
    assert engine.calls >= 3  # 2 failures + success (possibly more if multi-retry)


def test_layoutparser_failure_uses_heuristic(store: FilesystemDocumentStore) -> None:
    resilient = ResilientLayoutAnalyzer(
        primary=FakeLayout(fail=True),
        fallback=HeuristicLayoutAnalyzer(),
    )
    adapter = ScannedPDFAdapter(
        store,
        ocr_engine=FakeOCREngine(_sample_tokens()),
        ocrmypdf_engine=FakeOcrmypdf(available=False),  # type: ignore[arg-type]
        layout_analyzer=resilient,
        prefer_ocrmypdf=False,
    )
    canonical = adapter.to_canonical(store.resolve("pid-scan"))
    assert canonical.text_block_count() >= 1


def test_heuristic_layout_clusters_tokens() -> None:
    analyzer = HeuristicLayoutAnalyzer(line_y_tolerance=10)
    blocks = analyzer.analyze_tokens(_sample_tokens(), page_number=1)
    assert len(blocks) == 1
    assert blocks[0].bbox is not None
    assert blocks[0].confidence > 0


def test_supports_only_scanned(store: FilesystemDocumentStore) -> None:
    adapter = ScannedPDFAdapter(
        store,
        ocr_engine=FakeOCREngine(),
        ocrmypdf_engine=FakeOcrmypdf(available=False),  # type: ignore[arg-type]
        prefer_ocrmypdf=False,
    )
    assert adapter.supports(SourceFormat.SCANNED_PDF)
    assert not adapter.supports(SourceFormat.NATIVE_PDF)
