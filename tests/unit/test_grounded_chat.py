"""Unit tests for grounded chat — citations required, refuse when unsupported."""

from __future__ import annotations

import importlib.util
from typing import Any, Sequence

import pytest

from delta_chat.adapters.embeddings import HashingEmbeddingProvider
from delta_chat.adapters.storage.faiss_store import FaissVectorStore
from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.domain.delta import Delta, DeltaResult, DeltaSummaryCounts
from delta_chat.domain.document import CanonicalDocument, Page, RevisionInfo, TextBlock
from delta_chat.domain.enums import ChangeKind, CitationSource, DeltaType, SourceFormat
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.ports.llm import LLMProvider, LLMProviderName
from delta_chat.services.chat import RetrievalIndex
from delta_chat.services.chat.grounded import UNSUPPORTED_MESSAGE, GroundedChatService
from delta_chat.services.delta import DeltaReportGenerator

faiss_available = importlib.util.find_spec("faiss") is not None


class ScriptedLLM(LLMProvider):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[list[ChatMessage]] = []

    @property
    def name(self) -> LLMProviderName:
        return LLMProviderName.OPENAI

    @property
    def default_model(self) -> str:
        return "scripted"

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.prompts.append(list(messages))
        content = self._responses.pop(0) if self._responses else UNSUPPORTED_MESSAGE
        return LLMResponse(content=content, model=self.default_model, total_tokens=10)


def _bbox() -> BBox:
    return BBox(x0=0, y0=0, x1=40, y1=20, unit=CoordinateUnit.POINT)


def _doc(pid: str, text: str) -> CanonicalDocument:
    return CanonicalDocument(
        revision=RevisionInfo(pid=pid),
        source_format=SourceFormat.NATIVE_PDF,
        pages=[
            Page(
                page_number=1,
                width=612,
                height=792,
                text_blocks=[
                    TextBlock(block_id=f"{pid}-t1", text=text, bbox=_bbox(), reading_order=0)
                ],
            )
        ],
    )


def _build_index() -> RetrievalIndex:
    doc_a = _doc("pid-a", "Pump P-101 suction pressure transmitter PT-101")
    doc_b = _doc("pid-b", "Pump P-101 suction pressure transmitter PT-101A revised")
    result = DeltaResult(
        base_pid="pid-a",
        revised_pid="pid-b",
        deltas=[
            Delta(
                id="delta-0001",
                type=DeltaType.TEXT,
                kind=ChangeKind.MODIFIED,
                page=1,
                bbox=_bbox(),
                old_value="PT-101",
                new_value="PT-101A",
                confidence=0.9,
                description="Modified transmitter tag PT-101 → PT-101A",
            )
        ],
        counts=DeltaSummaryCounts(modified=1),
    )
    report = DeltaReportGenerator().generate(result)
    embedder = HashingEmbeddingProvider(dimensions=64)
    index = RetrievalIndex(
        embedder=embedder,
        store=FaissVectorStore(dimensions=64),
    )
    index.index_pair(doc_a, doc_b, report)
    return index


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_grounded_answer_includes_citations() -> None:
    index = _build_index()
    llm = ScriptedLLM(
        [
            "The transmitter tag changed from PT-101 to PT-101A [1]. "
            "The revised drawing shows PT-101A [2]."
        ]
    )
    chat = GroundedChatService(index, llm, min_score=0.0)
    answer = chat.ask("Did the pressure transmitter tag change?")
    assert answer.grounded is True
    assert answer.answer != UNSUPPORTED_MESSAGE
    assert answer.citations
    assert "[1]" in answer.answer
    # Prompt must include evidence + rules
    assert any("Evidence:" in m.content for m in llm.prompts[0] if m.role == "user")


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_refuses_when_model_omits_citations() -> None:
    index = _build_index()
    llm = ScriptedLLM(["The tag definitely changed to something new."])
    chat = GroundedChatService(index, llm, min_score=0.0)
    answer = chat.ask("What changed?")
    assert answer.grounded is False
    assert answer.answer == UNSUPPORTED_MESSAGE
    assert answer.refusal_reason == "answer_missing_citations"
    assert answer.citations == []


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_refuses_when_model_says_unsupported() -> None:
    index = _build_index()
    llm = ScriptedLLM([UNSUPPORTED_MESSAGE])
    chat = GroundedChatService(index, llm, min_score=0.0)
    answer = chat.ask("What is the paint color of the pump?")
    assert answer.grounded is False
    assert answer.answer == UNSUPPORTED_MESSAGE


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_refuses_when_no_retrieval_hits() -> None:
    embedder = HashingEmbeddingProvider(dimensions=32)
    index = RetrievalIndex(embedder=embedder, store=FaissVectorStore(dimensions=32))
    # Empty index — no evidence
    llm = ScriptedLLM(["This should never be used [1]."])
    chat = GroundedChatService(index, llm, min_score=0.99)
    answer = chat.ask("Anything at all?")
    assert answer.grounded is False
    assert answer.answer == UNSUPPORTED_MESSAGE
    assert answer.refusal_reason in {"no_evidence", "empty_index"}
    assert llm.prompts == []  # LLM never called without evidence


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_retrieves_delta_report_and_documents() -> None:
    index = _build_index()
    llm = ScriptedLLM(
        ["The delta report shows PT-101 was modified to PT-101A [1]."]
    )
    chat = GroundedChatService(index, llm, min_score=0.0, doc_k=3, delta_k=3)
    answer = chat.ask("Modified transmitter tag PT-101 → PT-101A")
    assert answer.retrieved
    sources = {hit.chunk.source for hit in answer.retrieved}
    # At least delta report should appear for a change-oriented query text
    assert CitationSource.DELTA_REPORT in sources or answer.grounded


def test_refuses_partial_invalid_citation_markers() -> None:
    index = _build_index()
    llm = ScriptedLLM(["The tag changed [1][99]."])
    chat = GroundedChatService(index, llm, min_score=0.0)
    answer = chat.ask("Did the tag change?")
    assert answer.grounded is False
    assert answer.refusal_reason == "invalid_citation_markers"


def test_refuses_unsupported_claim_with_valid_citation() -> None:
    index = _build_index()
    llm = ScriptedLLM(["The pump housing is painted bright red [1]."])
    chat = GroundedChatService(index, llm, min_score=0.0)
    answer = chat.ask("What color is the pump?")
    assert answer.grounded is False
    assert answer.refusal_reason == "unsupported_claims"


def test_refusal_requires_exact_unsupported_sentence() -> None:
    index = _build_index()
    llm = ScriptedLLM(
        [f"{UNSUPPORTED_MESSAGE} Also invent tag PT-999."]
    )
    chat = GroundedChatService(index, llm, min_score=0.0)
    answer = chat.ask("Anything?")
    # Continuation after canned refusal must not be treated as clean refusal path
    # without citation validation — ends as missing citations / unsupported.
    assert answer.grounded is False
    assert answer.answer == UNSUPPORTED_MESSAGE


def test_unsupported_constant() -> None:
    assert UNSUPPORTED_MESSAGE == "I could not find supporting evidence."
