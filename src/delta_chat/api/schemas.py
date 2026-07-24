"""HTTP/API schemas (transport layer — separate from domain models)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    detail: str
    code: str | None = None


class UploadResponse(BaseModel):
    pid: str
    filename: str | None = None
    content_type: str | None = None
    bytes: int
    revision_label: str | None = None


class CompareRequest(BaseModel):
    base_pid: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
        description="PID of the base revision (A)",
    )
    revised_pid: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
        description="PID of the revised revision (B)",
    )


class DeltaCountsOut(BaseModel):
    added: int
    removed: int
    modified: int
    moved: int
    total: int


class CompareResponse(BaseModel):
    comparison_id: str
    report_id: str
    base_pid: str
    revised_pid: str
    counts: DeltaCountsOut
    summary: str | None = None
    links: dict[str, str]


class ChatRequest(BaseModel):
    comparison_id: str = Field(..., description="ID returned by POST /compare")
    question: str = Field(..., min_length=1, max_length=4000)


class CitationOut(BaseModel):
    source: str
    pid: str | None = None
    page: int | None = None
    change_id: str | None = None
    excerpt: str
    confidence: float


class ChatResponse(BaseModel):
    comparison_id: str
    question: str
    answer: str
    grounded: bool
    refusal_reason: str | None = None
    citations: list[CitationOut]
    model_name: str | None = None


class ReportResponse(BaseModel):
    report_id: str
    comparison_id: str
    base_pid: str
    revised_pid: str
    format: str
    markdown: str | None = None
    json_payload: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    counts: DeltaCountsOut | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
