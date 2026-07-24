"""Tesseract OCR engine — word boxes + per-token confidence."""

from __future__ import annotations

import io
import logging
from typing import Any

from delta_chat.adapters.ocr.availability import pytesseract_available
from delta_chat.adapters.ocr.retry import with_retries
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.domain.ocr import OCRToken
from delta_chat.ports.ocr import OCREngine

logger = logging.getLogger(__name__)


class TesseractNotAvailableError(RuntimeError):
    pass


class TesseractOCREngine(OCREngine):
    """
    Page-image OCR via pytesseract ``image_to_data``.

    Returns word-level tokens with bounding boxes and confidence in [0, 1].
    """

    def __init__(
        self,
        *,
        lang: str = "eng",
        psm: int = 3,
        max_attempts: int = 3,
        base_delay_seconds: float = 0.25,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._lang = lang
        self._psm = psm
        self._max_attempts = max_attempts
        self._base_delay = base_delay_seconds
        self._log = logger_ or logger

    def recognize(self, image_bytes: bytes, *, page_number: int) -> list[OCRToken]:
        if not pytesseract_available():
            raise TesseractNotAvailableError(
                "pytesseract package and/or tesseract binary not available"
            )

        def _run() -> list[OCRToken]:
            return self._recognize_once(image_bytes, page_number=page_number)

        return with_retries(
            "tesseract.recognize",
            _run,
            max_attempts=self._max_attempts,
            base_delay_seconds=self._base_delay,
            log=self._log,
        )

    def _recognize_once(self, image_bytes: bytes, *, page_number: int) -> list[OCRToken]:
        import pytesseract
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes))
        config = f"--psm {self._psm}"
        data: dict[str, list[Any]] = pytesseract.image_to_data(
            image,
            lang=self._lang,
            config=config,
            output_type=pytesseract.Output.DICT,
        )

        tokens: list[OCRToken] = []
        n = len(data.get("text") or [])
        for i in range(n):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            try:
                conf_raw = float(data["conf"][i])
            except (TypeError, ValueError):
                conf_raw = -1.0
            if conf_raw < 0:
                continue
            conf = max(0.0, min(1.0, conf_raw / 100.0))
            x, y, w, h = (
                int(data["left"][i]),
                int(data["top"][i]),
                int(data["width"][i]),
                int(data["height"][i]),
            )
            tokens.append(
                OCRToken(
                    text=text,
                    bbox=BBox(
                        x0=float(x),
                        y0=float(y),
                        x1=float(x + w),
                        y1=float(y + h),
                        unit=CoordinateUnit.PIXEL,
                        confidence=conf,
                    ),
                    confidence=conf,
                    page_number=page_number,
                )
            )

        self._log.info(
            "tesseract.recognize.done",
            extra={"page": page_number, "tokens": len(tokens)},
        )
        return tokens
