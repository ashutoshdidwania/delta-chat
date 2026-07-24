"""Ground-truth and scorecard models for the evaluation harness."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from delta_chat.domain.document import CanonicalDocument
from delta_chat.domain.enums import ChangeKind, CitationSource, DeltaType


class ExpectedDelta(BaseModel):
    """
    One labeled change.

    Matching against predictions uses kind/type/page plus fuzzy text on
    ``old_value`` / ``new_value`` (and optional ``match_tokens``).
    """

    id: str
    kind: ChangeKind
    type: DeltaType = DeltaType.TEXT
    page: int = Field(default=1, ge=1)
    old_value: str | None = None
    new_value: str | None = None
    match_tokens: list[str] = Field(default_factory=list)
    notes: str | None = None
    # When true, a miss is recorded as a known / accepted limitation.
    known_hard: bool = False


class ExpectedQA(BaseModel):
    """Labeled question for grounded chat evaluation."""

    id: str
    question: str
    # Substrings that must appear in a non-refusal answer (case-insensitive).
    expected_answer_contains: list[str] = Field(default_factory=list)
    must_refuse: bool = False
    # Preferred citation sources (overlap scored; empty = any citation OK).
    expected_citation_sources: list[CitationSource] = Field(default_factory=list)
    # Deterministic LLM reply for offline eval (no API key).
    scripted_llm_response: str
    notes: str | None = None


class EvalCase(BaseModel):
    """One labeled document pair + expected deltas + Q&A."""

    case_id: str
    description: str = ""
    base: CanonicalDocument
    revised: CanonicalDocument
    expected_deltas: list[ExpectedDelta] = Field(default_factory=list)
    qa: list[ExpectedQA] = Field(default_factory=list)
    provenance: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class DeltaMatchDetail(BaseModel):
    gold_id: str
    predicted_id: str | None = None
    score: float = 0.0
    status: Literal["tp", "fn"] = "fn"
    notes: str | None = None


class DeltaMetrics(BaseModel):
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    matches: list[DeltaMatchDetail] = Field(default_factory=list)
    false_positive_ids: list[str] = Field(default_factory=list)
    false_negative_ids: list[str] = Field(default_factory=list)


class ChatQuestionResult(BaseModel):
    qa_id: str
    question: str
    answer: str
    grounded: bool
    correctness: float
    groundedness: float
    citation_accuracy: float
    cited_markers: list[int] = Field(default_factory=list)
    citation_sources: list[str] = Field(default_factory=list)
    refusal_reason: str | None = None
    failure_reason: str | None = None


class ChatMetrics(BaseModel):
    n_questions: int = 0
    correctness: float = 0.0
    groundedness: float = 0.0
    citation_accuracy: float = 0.0
    questions: list[ChatQuestionResult] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    case_id: str
    description: str = ""
    delta: DeltaMetrics
    chat: ChatMetrics
    predicted_delta_count: int = 0
    latency_ms: float = 0.0


class FailureRow(BaseModel):
    case_id: str
    category: Literal["delta_fn", "delta_fp", "chat_correctness", "chat_groundedness", "chat_citation"]
    item_id: str
    detail: str
    known_hard: bool = False


class Scorecard(BaseModel):
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_dir: str = ""
    n_cases: int = 0
    delta: DeltaMetrics = Field(default_factory=DeltaMetrics)
    chat: ChatMetrics = Field(default_factory=ChatMetrics)
    cases: list[EvalCaseResult] = Field(default_factory=list)
    failures: list[FailureRow] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
