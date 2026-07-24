"""Shared geometry primitives for the format-agnostic canonical model."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class CoordinateUnit(str, Enum):
    """Page coordinate system unit. Adapters normalize into one of these."""

    POINT = "point"  # PDF points (1/72")
    PIXEL = "pixel"  # raster / OCR
    MILLIMETER = "millimeter"
    NORMALIZED = "normalized"  # [0, 1] relative to page size


class Point2D(BaseModel):
    x: float
    y: float


class BBox(BaseModel):
    """
    Axis-aligned bounding box in page-local coordinates.

    Origin is top-left unless an adapter documents otherwise in metadata.
    """

    x0: float
    y0: float
    x1: float
    y1: float
    unit: CoordinateUnit = CoordinateUnit.POINT
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> BBox:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("BBox corners must satisfy x1>=x0 and y1>=y0")
        return self

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def center(self) -> Point2D:
        return Point2D(x=(self.x0 + self.x1) / 2.0, y=(self.y0 + self.y1) / 2.0)

    def iou(self, other: BBox) -> float:
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        union = self.area() + other.area() - inter
        return inter / union if union > 0 else 0.0


class GeometryKind(str, Enum):
    LINE = "line"
    POLYLINE = "polyline"
    POLYGON = "polygon"
    CIRCLE = "circle"
    ARC = "arc"
    PATH = "path"
    RECTANGLE = "rectangle"
    OTHER = "other"


class Geometry(BaseModel):
    """
    Format-agnostic vector/geometry primitive.

    CAD adapters (DWG) and PDF vector extractors map into this shape.
    Raster-only sources may omit geometries entirely.
    """

    geometry_id: str
    kind: GeometryKind
    bbox: BBox | None = None
    points: list[Point2D] = Field(default_factory=list)
    # Optional parametric fields (circle/arc); ignored when unused.
    center: Point2D | None = None
    radius: float | None = None
    start_angle: float | None = None
    end_angle: float | None = None
    layer: str | None = None
    stroke_width: float | None = None
    closed: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    attributes: dict[str, Any] = Field(default_factory=dict)


class PageRef(BaseModel):
    """Location pointer into a canonical document."""

    pid: str
    page_number: int = Field(ge=1)
    bbox: BBox | None = None
    content_id: str | None = None  # text_block_id or geometry_id
