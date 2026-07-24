"""Chat correctness, groundedness, and citation accuracy."""

from __future__ import annotations

import re

from delta_chat.domain.chat import GroundedAnswer
from delta_chat.domain.enums import CitationSource
from delta_chat.eval.models import ChatMetrics, ChatQuestionResult, ExpectedQA
from delta_chat.services.chat.grounded import UNSUPPORTED_MESSAGE

_CITATION_RE = re.compile(r"\[(\d+)\]")


def _contains_all(answer: str, needles: list[str]) -> bool:
    """Whole-token / boundary-aware substring checks (case-insensitive)."""
    hay = answer.lower()
    for needle in needles:
        n = needle.lower().strip()
        if not n:
            continue
        if not re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", hay):
            return False
    return True


def score_chat_answer(gold: ExpectedQA, answer: GroundedAnswer) -> ChatQuestionResult:
    """
    Score one Q&A exchange.

    * **Correctness** — refusal when required, else required substrings present.
    * **Groundedness** — answer is grounded (or a correct refusal).
    * **Citation accuracy** — cited indices exist; optional source overlap.
    """
    text = (answer.answer or "").strip()
    markers = [int(m) for m in _CITATION_RE.findall(text)]
    sources = [c.source.value for c in answer.citations]
    failure: str | None = None

    # --- Correctness ---
    if gold.must_refuse:
        refused = (not answer.grounded) and (
            text == UNSUPPORTED_MESSAGE or answer.refusal_reason is not None
        )
        correctness = 1.0 if refused else 0.0
        if not refused:
            failure = "expected refusal but model answered"
    else:
        if not answer.grounded or text == UNSUPPORTED_MESSAGE:
            correctness = 0.0
            failure = answer.refusal_reason or "unexpected refusal / ungrounded"
        elif gold.expected_answer_contains and not _contains_all(
            text, gold.expected_answer_contains
        ):
            correctness = 0.0
            failure = f"missing expected tokens: {gold.expected_answer_contains}"
        else:
            correctness = 1.0

    # --- Groundedness ---
    if gold.must_refuse:
        groundedness = 1.0 if (not answer.grounded or text == UNSUPPORTED_MESSAGE) else 0.0
    else:
        groundedness = 1.0 if (answer.grounded and bool(answer.citations) and bool(markers)) else 0.0
        if groundedness < 1.0 and failure is None:
            failure = "answer not grounded with citations"

    # --- Citation accuracy ---
    if gold.must_refuse:
        citation_accuracy = 1.0 if not markers else 0.0
    elif not markers:
        citation_accuracy = 0.0
        if failure is None:
            failure = "no citation markers in answer"
    else:
        n_evidence = max(len(answer.retrieved), 1)
        valid = sum(1 for m in markers if 1 <= m <= n_evidence)
        marker_score = valid / len(markers)

        source_score = 1.0
        if gold.expected_citation_sources:
            wanted = {
                s.value if isinstance(s, CitationSource) else str(s)
                for s in gold.expected_citation_sources
            }
            have = set(sources)
            overlap = len(wanted & have) / len(wanted) if wanted else 1.0
            source_score = overlap

        citation_accuracy = round(0.7 * marker_score + 0.3 * source_score, 4)

    return ChatQuestionResult(
        qa_id=gold.id,
        question=gold.question,
        answer=text,
        grounded=answer.grounded,
        correctness=correctness,
        groundedness=groundedness,
        citation_accuracy=citation_accuracy,
        cited_markers=markers,
        citation_sources=sources,
        refusal_reason=answer.refusal_reason,
        failure_reason=failure,
    )


def aggregate_chat(results: list[ChatQuestionResult]) -> ChatMetrics:
    n = len(results)
    if n == 0:
        return ChatMetrics()
    return ChatMetrics(
        n_questions=n,
        correctness=round(sum(r.correctness for r in results) / n, 4),
        groundedness=round(sum(r.groundedness for r in results) / n, 4),
        citation_accuracy=round(sum(r.citation_accuracy for r in results) / n, 4),
        questions=results,
    )
