"""OCRmyPDF pipeline — prefer when available; produces a searchable PDF."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from delta_chat.adapters.ocr.availability import ocrmypdf_available
from delta_chat.adapters.ocr.retry import with_retries

logger = logging.getLogger(__name__)


class OcrmypdfNotAvailableError(RuntimeError):
    pass


class OcrmypdfEngine:
    """
    Document-level OCR via OCRmyPDF (wraps Tesseract under the hood).

    Returns PDF bytes with an embedded text layer. Callers may then extract
    words/bboxes from the searchable PDF or still run page-level Tesseract
    for per-token confidence.
    """

    def __init__(
        self,
        *,
        language: str = "eng",
        max_attempts: int = 3,
        base_delay_seconds: float = 0.5,
        deskew: bool = True,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._language = language
        self._max_attempts = max_attempts
        self._base_delay = base_delay_seconds
        self._deskew = deskew
        self._log = logger_ or logger

    @property
    def available(self) -> bool:
        return ocrmypdf_available()

    def ocr_pdf(self, pdf_bytes: bytes) -> bytes:
        if not self.available:
            raise OcrmypdfNotAvailableError(
                "ocrmypdf package and/or tesseract binary not available"
            )

        def _run() -> bytes:
            return self._ocr_once(pdf_bytes)

        return with_retries(
            "ocrmypdf.ocr_pdf",
            _run,
            max_attempts=self._max_attempts,
            base_delay_seconds=self._base_delay,
            log=self._log,
        )

    def _ocr_once(self, pdf_bytes: bytes) -> bytes:
        import ocrmypdf

        with tempfile.TemporaryDirectory(prefix="delta_ocr_") as tmp:
            src = Path(tmp) / "input.pdf"
            dst = Path(tmp) / "output.pdf"
            src.write_bytes(pdf_bytes)
            self._log.info("ocrmypdf.start", extra={"bytes_in": len(pdf_bytes)})
            ocrmypdf.ocr(
                src,
                dst,
                language=self._language,
                deskew=self._deskew,
                force_ocr=True,
                progress_bar=False,
                optimize=0,
            )
            out = dst.read_bytes()
            self._log.info("ocrmypdf.done", extra={"bytes_out": len(out)})
            return out
