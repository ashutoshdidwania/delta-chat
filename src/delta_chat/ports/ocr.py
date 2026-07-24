"""OCR port — used by scanned-PDF adapter only."""

from __future__ import annotations

from abc import ABC, abstractmethod

from delta_chat.domain.ocr import OCRToken


class OCREngine(ABC):
    """Recover text + bounding boxes from a raster page image."""

    @abstractmethod
    def recognize(self, image_bytes: bytes, *, page_number: int) -> list[OCRToken]:
        raise NotImplementedError
