"""Grounded chat — retrieve evidence, answer only with citations, refuse otherwise."""

from __future__ import annotations

import logging
import re
from typing import Sequence

from rapidfuzz import fuzz

from delta_chat.domain.chat import (
    ChatMessage,
    Citation,
    GroundedAnswer,
    RetrievedChunk,
    RetrievalResult,
)
from delta_chat.domain.enums import CitationSource
from delta_chat.ports.llm import LLMProvider
from delta_chat.ports.observability import Tracer
from delta_chat.services.chat.chunker import citations_from_retrieved
from delta_chat.services.chat.index import RetrievalIndex

logger = logging.getLogger(__name__)

UNSUPPORTED_MESSAGE = "I could not find supporting evidence."

_SYSTEM_PROMPT = """\
You are a grounded document assistant for engineering drawing revisions.

Rules (mandatory):
1. Use ONLY the evidence blocks provided below. Do not use outside knowledge.
2. Every sentence you write MUST include at least one citation marker like [1] or [2].
3. If the evidence is insufficient to answer, reply with EXACTLY this sentence and nothing else:
I could not find supporting evidence.
4. Never invent PIDs, pages, dimensions, or changes that are not in the evidence.
5. Prefer the delta report for "what changed?" questions; use document evidence for content questions.
6. Do not add any text after the unsupported sentence.
"""

_CITATION_RE = re.compile(r"\[(\d+)\]")
# Prefer splitting on end punctuation followed by whitespace/capital, else fall back.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])|(?<=\n)")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{1,}")

# Minimum token-overlap / fuzzy support between a claim sentence and its cited evidence.
_SUPPORT_THRESHOLD = 0.28


class GroundedChatService:
    """
    Grounded Q&A over Document A, Document B, and the delta report.

    Flow: question → retrieve (docs + delta) → LLM with strict citation protocol
    → validate citations + evidence support → ``GroundedAnswer``.
    """

    def __init__(
        self,
        index: RetrievalIndex,
        llm: LLMProvider,
        *,
        doc_k: int = 6,
        delta_k: int = 4,
        min_score: float = 0.15,
        temperature: float = 0.0,
        max_tokens: int = 800,
        tracer: Tracer | None = None,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._index = index
        self._llm = llm
        self._doc_k = doc_k
        self._delta_k = delta_k
        self._min_score = min_score
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._tracer = tracer
        self._log = logger_ or logger

    def ask(self, question: str) -> GroundedAnswer:
        question = (question or "").strip()
        if not question:
            return self._refuse(question, retrieved=[], reason="empty_question")

        if not self._index.has_content:
            return self._refuse(question, retrieved=[], reason="empty_index")

        if self._tracer is None:
            return self._ask_impl(question)

        with self._tracer.start_span(
            "chat.ask",
            attributes={"question_chars": len(question)},
        ) as span:
            answer = self._ask_impl(question)
            span.set_attribute("grounded", answer.grounded)
            span.set_attribute("citations", len(answer.citations))
            if answer.refusal_reason:
                span.set_attribute("refusal_reason", answer.refusal_reason)
            return answer

    def _ask_impl(self, question: str) -> GroundedAnswer:
        retrieval = self._retrieve_evidence(question)
        # Single policy: keep hits that clear min_score (docs + delta alike).
        usable = [hit for hit in retrieval.chunks if hit.score >= self._min_score]
        # Always allow top delta hits even if scores are weak — change Qs depend on them.
        if not any(h.chunk.source is CitationSource.DELTA_REPORT for h in usable):
            delta_hits = [
                h for h in retrieval.chunks if h.chunk.source is CitationSource.DELTA_REPORT
            ][: self._delta_k]
            usable = _merge_hits(usable, delta_hits)

        if not usable:
            self._log.info("grounded_chat.no_evidence", extra={"question": question[:120]})
            return self._refuse(question, retrieved=retrieval.chunks, reason="no_evidence")

        evidence_blocks = _format_evidence(usable)
        messages = [
            ChatMessage(role="system", content=_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=(
                    f"Question:\n{question}\n\n"
                    f"Evidence:\n{evidence_blocks}\n\n"
                    "Answer with citations on every sentence."
                ),
            ),
        ]

        response = self._llm.complete(
            messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        answer_text = (response.content or "").strip()
        return self._validate_and_attach(
            question=question,
            answer_text=answer_text,
            evidence=usable,
            model_name=response.model,
            token_usage={
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "total_tokens": response.total_tokens,
            },
        )

    def _retrieve_evidence(self, question: str) -> RetrievalResult:
        def _run() -> RetrievalResult:
            docs = self._index.retrieve(
                question,
                sources=[CitationSource.PID_A, CitationSource.PID_B],
                k=self._doc_k,
            )
            delta = self._index.retrieve(
                question,
                sources=[CitationSource.DELTA_REPORT],
                k=self._delta_k,
            )
            merged = _merge_hits(docs.chunks, delta.chunks)
            citations = citations_from_retrieved(merged)
            self._log.info(
                "grounded_chat.retrieved",
                extra={
                    "doc_hits": len(docs.chunks),
                    "delta_hits": len(delta.chunks),
                    "merged": len(merged),
                },
            )
            return RetrievalResult(query=question, chunks=merged, citations=citations)

        if self._tracer is None:
            return _run()
        with self._tracer.start_span("chat.retrieve") as span:
            result = _run()
            span.set_attribute("hits", len(result.chunks))
            return result

    def _validate_and_attach(
        self,
        *,
        question: str,
        answer_text: str,
        evidence: list[RetrievedChunk],
        model_name: str | None,
        token_usage: dict[str, int],
    ) -> GroundedAnswer:
        if _is_unsupported(answer_text):
            return GroundedAnswer(
                answer=UNSUPPORTED_MESSAGE,
                citations=[],
                grounded=False,
                refusal_reason="model_reported_insufficient_evidence",
                retrieved=evidence,
                model_name=model_name,
                token_usage=token_usage,
            )

        if not _every_sentence_has_citation(answer_text):
            self._log.warning(
                "grounded_chat.missing_sentence_citations",
                extra={"question": question[:120]},
            )
            return self._refuse(
                question,
                retrieved=evidence,
                reason="answer_missing_citations",
                model_name=model_name,
                token_usage=token_usage,
            )

        indices = {int(n) for n in _CITATION_RE.findall(answer_text)}
        valid_indices = {i for i in indices if 1 <= i <= len(evidence)}
        # Refuse if ANY marker is out of range (partial invalid cites are unsafe).
        if indices != valid_indices or not valid_indices:
            return self._refuse(
                question,
                retrieved=evidence,
                reason="invalid_citation_markers",
                model_name=model_name,
                token_usage=token_usage,
            )

        if not _claims_supported_by_citations(answer_text, evidence):
            return self._refuse(
                question,
                retrieved=evidence,
                reason="unsupported_claims",
                model_name=model_name,
                token_usage=token_usage,
            )

        citations = [_hit_to_citation(evidence[i - 1]) for i in sorted(valid_indices)]
        return GroundedAnswer(
            answer=answer_text,
            citations=citations,
            grounded=True,
            refusal_reason=None,
            retrieved=evidence,
            model_name=model_name,
            token_usage=token_usage,
        )

    def _refuse(
        self,
        question: str,
        *,
        retrieved: list[RetrievedChunk],
        reason: str,
        model_name: str | None = None,
        token_usage: dict[str, int] | None = None,
    ) -> GroundedAnswer:
        self._log.info(
            "grounded_chat.refuse",
            extra={"reason": reason, "question": (question or "")[:120]},
        )
        return GroundedAnswer(
            answer=UNSUPPORTED_MESSAGE,
            citations=[],
            grounded=False,
            refusal_reason=reason,
            retrieved=retrieved,
            model_name=model_name,
            token_usage=token_usage or {},
        )


def _format_evidence(hits: Sequence[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for i, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        loc = [f"source={chunk.source.value}"]
        if chunk.pid:
            loc.append(f"pid={chunk.pid}")
        if chunk.page is not None:
            loc.append(f"page={chunk.page}")
        if chunk.change_id:
            loc.append(f"change_id={chunk.change_id}")
        loc.append(f"score={hit.score:.3f}")
        header = f"[{i}] (" + ", ".join(loc) + ")"
        body = chunk.text.strip()
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def _merge_hits(
    doc_hits: Sequence[RetrievedChunk],
    delta_hits: Sequence[RetrievedChunk],
) -> list[RetrievedChunk]:
    seen: set[str] = set()
    merged: list[RetrievedChunk] = []
    for hit in list(delta_hits) + sorted(doc_hits, key=lambda h: h.score, reverse=True):
        cid = hit.chunk.chunk_id
        if cid in seen:
            continue
        seen.add(cid)
        merged.append(hit)
    return [
        RetrievedChunk(chunk=h.chunk, score=h.score, rank=i)
        for i, h in enumerate(merged, start=1)
    ]


def _hit_to_citation(hit: RetrievedChunk) -> Citation:
    excerpt = " ".join(hit.chunk.text.split())
    if len(excerpt) > 400:
        excerpt = excerpt[:399] + "…"
    return Citation(
        source=hit.chunk.source,
        pid=hit.chunk.pid,
        page=hit.chunk.page,
        bbox=hit.chunk.bbox,
        change_id=hit.chunk.change_id,
        excerpt=excerpt,
        confidence=max(0.0, min(1.0, float(hit.score))),
    )


def _is_unsupported(text: str) -> bool:
    """Exact match only — refuse hallucinated continuations after the canned sentence."""
    normalized = " ".join(text.strip().lower().split())
    target = " ".join(UNSUPPORTED_MESSAGE.lower().split())
    return normalized == target


def _split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(stripped) if p and p.strip()]
    if len(parts) <= 1:
        # Fallback: classical .!? split for short answers
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
    return parts


def _every_sentence_has_citation(text: str) -> bool:
    sentences = _split_sentences(text)
    if not sentences:
        return bool(_CITATION_RE.search(text))
    return all(_CITATION_RE.search(sentence) for sentence in sentences)


def _claims_supported_by_citations(
    answer_text: str,
    evidence: Sequence[RetrievedChunk],
) -> bool:
    """
    Each sentence must be supported by cited evidence (token/fuzzy overlap).

    Falls back to the full evidence pack (everything shown to the model) so a
    valid ``[n]`` that points at a sibling chunk in the same prompt is not
    refused when the claim is still grounded in retrieved text. Claims with
    no support anywhere in the pack (e.g. invented paint color) still fail.
    """
    pack_blob = " ".join(h.chunk.text for h in evidence).lower()
    pack_tokens = {t.lower() for t in _TOKEN_RE.findall(pack_blob) if len(t) > 2}
    stop = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "does",
        "what",
        "say",
        "says",
        "about",
        "note",
        "yes",
        "was",
        "were",
        "are",
        "changed",
        "change",
        "appears",
        "include",
        "includes",
        "evidence",
        "documents",
        "document",
        "before",
        "service",
    }

    for sentence in _split_sentences(answer_text):
        markers = [int(n) for n in _CITATION_RE.findall(sentence)]
        if not markers:
            return False
        claim = _CITATION_RE.sub(" ", sentence)
        claim_tokens = {
            t.lower()
            for t in _TOKEN_RE.findall(claim)
            if len(t) > 2 and t.lower() not in stop
        }
        if not claim_tokens:
            continue

        supported = False
        for m in markers:
            if not (1 <= m <= len(evidence)):
                return False
            blob = evidence[m - 1].chunk.text.lower()
            evidence_tokens = {t.lower() for t in _TOKEN_RE.findall(blob) if len(t) > 2}
            overlap = len(claim_tokens & evidence_tokens) / max(len(claim_tokens), 1)
            fuzzy = fuzz.token_set_ratio(claim.lower(), blob) / 100.0
            if overlap >= _SUPPORT_THRESHOLD or fuzzy >= 0.55:
                supported = True
                break

        if not supported:
            pack_overlap = len(claim_tokens & pack_tokens) / max(len(claim_tokens), 1)
            pack_fuzzy = fuzz.token_set_ratio(claim.lower(), pack_blob) / 100.0
            if pack_overlap >= _SUPPORT_THRESHOLD or pack_fuzzy >= 0.55:
                supported = True

        if not supported:
            return False
    return True
