"""Ingest adapters."""

from delta_chat.adapters.ingest.base import BaseFormatAdapter
from delta_chat.adapters.ingest.dwg import DWGAdapter, DwgStubAdapter, create_stub_dwg_adapter
from delta_chat.adapters.ingest.dwg_backend import (
    DwgBackendNotImplementedError,
    EzdxfDwgBackend,
    StubDwgBackend,
    build_dwg_backend,
)
from delta_chat.adapters.ingest.exceptions import (
    AdapterError,
    DocumentNotFoundError,
    ExtractionError,
    UnsupportedFormatError,
)
from delta_chat.adapters.ingest.native_pdf import NativePDFAdapter, NativePdfExtraction
from delta_chat.adapters.ingest.registry import AdapterRegistry
from delta_chat.adapters.ingest.scanned_pdf import ScannedPDFAdapter, ScannedPdfExtraction

__all__ = [
    "AdapterError",
    "AdapterRegistry",
    "BaseFormatAdapter",
    "DWGAdapter",
    "DocumentNotFoundError",
    "DwgBackendNotImplementedError",
    "DwgStubAdapter",
    "ExtractionError",
    "EzdxfDwgBackend",
    "NativePDFAdapter",
    "NativePdfExtraction",
    "ScannedPDFAdapter",
    "ScannedPdfExtraction",
    "StubDwgBackend",
    "UnsupportedFormatError",
    "build_dwg_backend",
    "create_stub_dwg_adapter",
]
