"""Availability probes for optional OCR / layout tooling."""

from __future__ import annotations

import importlib.util
import logging
import shutil

logger = logging.getLogger(__name__)


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def tesseract_binary_available() -> bool:
    return shutil.which("tesseract") is not None


def ocrmypdf_available() -> bool:
    """OCRmyPDF Python package + tesseract binary both required."""
    ok = has_module("ocrmypdf") and tesseract_binary_available()
    logger.debug("probe.ocrmypdf", extra={"available": ok})
    return ok


def pytesseract_available() -> bool:
    ok = has_module("pytesseract") and tesseract_binary_available()
    logger.debug("probe.pytesseract", extra={"available": ok})
    return ok


def layoutparser_available() -> bool:
    ok = has_module("layoutparser")
    logger.debug("probe.layoutparser", extra={"available": ok})
    return ok
