"""Delta report domain — human Markdown + machine JSON."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from delta_chat.domain.delta import DeltaResult


class ConfidenceSummary(BaseModel):
    mean: float = 0.0
    min: float | None = None
    max: float | None = None
    count: int = 0
    by_band: dict[str, int] = Field(default_factory=dict)
    by_kind: dict[str, float] = Field(default_factory=dict)
    by_type: dict[str, float] = Field(default_factory=dict)


class ReportSummary(BaseModel):
    headline: str
    total_changes: int = 0
    pages_touched: int = 0
    high_confidence: int = 0
    low_confidence: int = 0


class DeltaReport(BaseModel):
    """
    First-class retrievable artifact for chat and eval.

    ``markdown`` — human-readable report
    ``json_payload`` — machine-parseable mirror (counts, pages, confidence, deltas)
    """

    base_pid: str
    revised_pid: str
    result: DeltaResult
    markdown: str
    json_payload: dict[str, Any] = Field(default_factory=dict)
    report_id: str | None = None
    summary: ReportSummary | None = None
    confidence: ConfidenceSummary | None = None
