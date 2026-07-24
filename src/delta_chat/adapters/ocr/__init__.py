"""OCR / layout adapter package."""

from delta_chat.adapters.ocr.availability import (
    layoutparser_available,
    ocrmypdf_available,
    pytesseract_available,
)
from delta_chat.adapters.ocr.layout import (
    HeuristicLayoutAnalyzer,
    LayoutParserAnalyzer,
    ResilientLayoutAnalyzer,
    build_layout_analyzer,
)
from delta_chat.adapters.ocr.ocrmypdf_engine import OcrmypdfEngine
from delta_chat.adapters.ocr.retry import RetryExhaustedError, with_retries
from delta_chat.adapters.ocr.tesseract_engine import TesseractOCREngine

__all__ = [
    "HeuristicLayoutAnalyzer",
    "LayoutParserAnalyzer",
    "OcrmypdfEngine",
    "ResilientLayoutAnalyzer",
    "RetryExhaustedError",
    "TesseractOCREngine",
    "build_layout_analyzer",
    "layoutparser_available",
    "ocrmypdf_available",
    "pytesseract_available",
    "with_retries",
]
