"""Unit tests for DWG adapter seam (stub + ezdxf backend + registry)."""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_chat.adapters.ingest.dwg import DWGAdapter, create_stub_dwg_adapter
from delta_chat.adapters.ingest.dwg_backend import (
    DwgBackendNotImplementedError,
    EzdxfDwgBackend,
    StubDwgBackend,
    build_dwg_backend,
    ezdxf_available,
    looks_like_dwg,
)
from delta_chat.adapters.ingest.exceptions import UnsupportedFormatError
from delta_chat.adapters.ingest.native_pdf import NativePDFAdapter
from delta_chat.adapters.ingest.registry import AdapterRegistry
from delta_chat.adapters.storage.filesystem import FilesystemDocumentStore
from delta_chat.domain.document import CanonicalDocument, DocumentBytes
from delta_chat.domain.enums import SourceFormat
from delta_chat.ports.dwg import DwgBackend, DwgExtraction, DwgModelspace


def _fake_dwg_bytes() -> bytes:
    # Minimal DWG version sentinel (not a valid drawing — stub backend only).
    return b"AC1032" + b"\x00" * 64


def _minimal_dxf() -> bytes:
    return b"""0
SECTION
2
HEADER
0
ENDSEC
0
SECTION
2
ENTITIES
0
LINE
8
0
10
0.0
20
0.0
11
10.0
21
10.0
0
TEXT
8
0
10
1.0
20
1.0
40
0.5
1
PUMP-P101
0
ENDSEC
0
EOF
"""


@pytest.fixture
def store(tmp_path: Path) -> FilesystemDocumentStore:
    dwg_path = tmp_path / "rev-a.dwg"
    dwg_path.write_bytes(_fake_dwg_bytes())
    dxf_path = tmp_path / "rev-b.dxf"
    dxf_path.write_bytes(_minimal_dxf())
    return FilesystemDocumentStore(
        registry={
            "pid-dwg": dwg_path,
            "pid-dxf": dxf_path,
        }
    )


def test_looks_like_dwg_by_magic_and_extension() -> None:
    assert looks_like_dwg(_fake_dwg_bytes(), "x.dwg")
    assert looks_like_dwg(_minimal_dxf(), "x.dxf")
    assert not looks_like_dwg(b"%PDF-1.7", "x.pdf")


def test_stub_backend_returns_typed_extraction() -> None:
    backend = StubDwgBackend(mode="stub_document")
    doc = DocumentBytes(pid="p", content=_fake_dwg_bytes(), filename="a.dwg")
    extraction = backend.parse(doc)
    assert extraction.stub is True
    assert extraction.spaces
    assert backend.name.startswith("stub")


def test_stub_backend_raise_mode() -> None:
    backend = StubDwgBackend(mode="raise")
    doc = DocumentBytes(pid="p", content=_fake_dwg_bytes(), filename="a.dwg")
    with pytest.raises(DwgBackendNotImplementedError):
        backend.parse(doc)


def test_dwg_adapter_to_canonical_stub(store: FilesystemDocumentStore) -> None:
    adapter = create_stub_dwg_adapter(store)
    canonical = adapter.ingest("pid-dwg")
    assert isinstance(canonical, CanonicalDocument)
    assert canonical.source_format is SourceFormat.DWG
    assert canonical.metadata.stub is True
    assert canonical.page_count() >= 1
    assert canonical.confidence.source.value == "inferred"
    assert adapter.supports(SourceFormat.DWG)
    assert not adapter.supports(SourceFormat.NATIVE_PDF)


def test_dwg_adapter_detect_rejects_pdf(store: FilesystemDocumentStore, tmp_path: Path) -> None:
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    store.register("pid-pdf", pdf)
    adapter = create_stub_dwg_adapter(store)
    with pytest.raises(UnsupportedFormatError):
        adapter.detect_format(store.resolve("pid-pdf"))


def test_dwg_adapter_raise_on_parse(store: FilesystemDocumentStore) -> None:
    adapter = create_stub_dwg_adapter(store, raise_on_parse=True)
    with pytest.raises(NotImplementedError):
        adapter.extract(store.resolve("pid-dwg"))


def test_custom_backend_injected_without_adapter_changes(
    store: FilesystemDocumentStore,
) -> None:
    """Future backends plug in via DI — DWGAdapter code stays untouched."""

    class FakeProductionBackend(DwgBackend):
        @property
        def name(self) -> str:
            return "future-oda"

        def can_parse(self, document: DocumentBytes) -> bool:
            return True

        def parse(self, document: DocumentBytes) -> DwgExtraction:
            return DwgExtraction(
                pid=document.pid,
                spaces=[
                    DwgModelspace(name="Model", width=100, height=80),
                ],
                stub=False,
                backend_name=self.name,
                layers=["0", "EQUIPMENT"],
            )

    adapter = DWGAdapter(store, backend=FakeProductionBackend())
    canonical = adapter.to_canonical(store.resolve("pid-dwg"))
    assert canonical.metadata.stub is False
    assert canonical.confidence.value == 1.0
    assert adapter.backend_name == "future-oda"
    assert "EQUIPMENT" in (canonical.revision.extra.get("layers") or [])


def test_registry_routes_dwg_without_service_changes(
    store: FilesystemDocumentStore,
    tmp_path: Path,
) -> None:
    import fitz

    pdf_path = tmp_path / "n.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello native PDF text content")
    doc.save(pdf_path)
    doc.close()
    store.register("pid-pdf", pdf_path)

    registry = AdapterRegistry(
        [
            NativePDFAdapter(store),
            create_stub_dwg_adapter(store),
        ]
    )
    assert registry.detect(store.resolve("pid-dwg")) is SourceFormat.DWG
    assert registry.detect(store.resolve("pid-pdf")) is SourceFormat.NATIVE_PDF
    dwg_doc = registry.to_canonical(store.resolve("pid-dwg"))
    assert dwg_doc.source_format is SourceFormat.DWG


def test_registry_register_extends_formats(store: FilesystemDocumentStore) -> None:
    registry = AdapterRegistry([create_stub_dwg_adapter(store)])
    assert registry.get_for_format(SourceFormat.DWG)
    registry.register(create_stub_dwg_adapter(store))
    assert len(registry.adapters()) == 2


@pytest.mark.skipif(not ezdxf_available(), reason="ezdxf not installed")
def test_ezdxf_backend_parses_minimal_dxf(store: FilesystemDocumentStore) -> None:
    backend = EzdxfDwgBackend()
    document = store.resolve("pid-dxf")
    extraction = backend.parse(document)
    assert extraction.stub is False
    assert extraction.backend_name == "ezdxf"
    total = sum(len(s.text_blocks) + len(s.geometries) for s in extraction.spaces)
    assert total >= 1


@pytest.mark.skipif(not ezdxf_available(), reason="ezdxf not installed")
def test_dwg_adapter_with_ezdxf_dxf(store: FilesystemDocumentStore) -> None:
    adapter = DWGAdapter(store, backend=EzdxfDwgBackend())
    canonical = adapter.to_canonical(store.resolve("pid-dxf"))
    assert canonical.source_format is SourceFormat.DWG
    assert canonical.metadata.stub is False
    assert canonical.element_count() >= 1


def test_build_dwg_backend_falls_back_to_stub() -> None:
    backend = build_dwg_backend(prefer_ezdxf=False)
    assert isinstance(backend, StubDwgBackend)
