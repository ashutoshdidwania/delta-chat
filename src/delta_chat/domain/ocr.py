"""OCR token model — kept separate from chat to avoid port coupling."""

from __future__ import annotations

from pydantic import BaseModel, Field

from delta_chat.domain.geometry import BBox


class OCRToken(BaseModel):
    text: str
    bbox: BBox
    confidence: float = Field(ge=0.0, le=1.0)
    page_number: int = Field(ge=1)
