"""Delta domain models — structured changes between two revisions."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, computed_field

from delta_chat.domain.enums import (
    AlignmentStatus,
    ChangeKind,
    DeltaType,
    ElementType,
    MatchKind,
)
from delta_chat.domain.geometry import BBox


class Alignment(BaseModel):
    """
    One aligned pair (or unpaired add/delete) between base and revised content.

    ``score`` is the combined similarity used for matching (text + spatial).
    ``confidence`` is how trustworthy the alignment decision is.
    ``match_kind`` classifies moved / modified / added / deleted / identical.
    """

    status: AlignmentStatus
    match_kind: MatchKind
    base_element_id: str | None = None
    revised_element_id: str | None = None
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    text_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    spatial_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    base_page: int | None = Field(default=None, ge=1)
    revised_page: int | None = Field(default=None, ge=1)
    base_text: str | None = None
    revised_text: str | None = None
    base_bbox: BBox | None = None
    revised_bbox: BBox | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class AlignmentResult(BaseModel):
    """Full alignment output for a document pair."""

    base_pid: str
    revised_pid: str
    alignments: list[Alignment] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)

    def by_kind(self, kind: MatchKind) -> list[Alignment]:
        return [a for a in self.alignments if a.match_kind is kind]

    @property
    def matched(self) -> list[Alignment]:
        return [a for a in self.alignments if a.status is AlignmentStatus.MATCHED]


class Delta(BaseModel):
    """
    One meaningful change from base → revised.

    Fields follow the assignment contract: id, type, page, bbox,
    old/new values, confidence, description.
    """

    id: str
    type: DeltaType
    kind: ChangeKind
    page: int = Field(ge=1)
    bbox: BBox | None = None
    old_value: str | None = None
    new_value: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    description: str
    base_element_id: str | None = None
    revised_element_id: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)

    # ---- backward-compatible aliases used by earlier sketches ----

    @computed_field  # type: ignore[prop-decorator]
    @property
    def change_id(self) -> str:
        return self.id

    @computed_field  # type: ignore[prop-decorator]
    @property
    def element_type(self) -> ElementType:
        return _delta_type_to_element_type(self.type)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def before_text(self) -> str | None:
        return self.old_value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def after_text(self) -> str | None:
        return self.new_value


# Prefer ``Delta``; keep the old name importable.
DeltaChange = Delta


class DeltaSummaryCounts(BaseModel):
    added: int = 0
    removed: int = 0
    modified: int = 0
    moved: int = 0

    @property
    def total(self) -> int:
        return self.added + self.removed + self.modified + self.moved


class DeltaResult(BaseModel):
    base_pid: str
    revised_pid: str
    deltas: list[Delta] = Field(default_factory=list)
    counts: DeltaSummaryCounts = Field(default_factory=DeltaSummaryCounts)
    alignment_stats: dict[str, Any] = Field(default_factory=dict)
    engine_version: str = "0.1.0"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def changes(self) -> list[Delta]:
        """Alias for ``deltas`` (earlier architecture naming)."""
        return self.deltas


def _delta_type_to_element_type(delta_type: DeltaType) -> ElementType:
    mapping = {
        DeltaType.TEXT: ElementType.TEXT,
        DeltaType.NOTE: ElementType.NOTE,
        DeltaType.DIMENSION: ElementType.DIMENSION,
        DeltaType.TABLE: ElementType.TABLE_CELL,
        DeltaType.GEOMETRY: ElementType.GEOMETRY,
    }
    return mapping[delta_type]
