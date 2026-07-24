"""Chat / RAG domain models — grounded answers with citations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from delta_chat.domain.enums import CitationSource
from delta_chat.domain.geometry import BBox


class ChatMessage(BaseModel):
    role: str  # system | user | assistant
    content: str


class Chunk(BaseModel):
    chunk_id: str
    source: CitationSource
    pid: str | None = None
    page: int | None = None
    bbox: BBox | None = None
    change_id: str | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int


class Citation(BaseModel):
    source: CitationSource
    pid: str | None = None
    page: int | None = None
    bbox: BBox | None = None
    change_id: str | None = None
    excerpt: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RetrievalResult(BaseModel):
    """Retriever output — chunks + citations, no LLM involvement."""

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return bool(self.citations)


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool = True
    refusal_reason: str | None = None
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    model_name: str | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)
