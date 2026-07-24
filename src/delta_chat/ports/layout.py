"""Layout analysis port — regions used to structure OCR into text blocks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

from pydantic import BaseModel, Field

from delta_chat.domain.geometry import BBox


class LayoutBlockType(str, Enum):
    TITLE = "title"
    TEXT = "text"
    LIST = "list"
    TABLE = "table"
    FIGURE = "figure"
    HEADER = "header"
    FOOTER = "footer"
    UNKNOWN = "unknown"


class LayoutBlock(BaseModel):
    block_id: str
    block_type: LayoutBlockType
    bbox: BBox
    confidence: float = Field(ge=0.0, le=1.0)


class LayoutAnalyzer(ABC):
    """Detect layout regions on a raster page image."""

    @abstractmethod
    def analyze(self, image_bytes: bytes, *, page_number: int) -> list[LayoutBlock]:
        raise NotImplementedError
