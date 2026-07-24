"""Run labeled eval cases end-to-end and build a scorecard."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

from delta_chat.adapters.embeddings import HashingEmbeddingProvider
from delta_chat.adapters.storage.faiss_store import FaissVectorStore
from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.domain.delta import DeltaResult
from delta_chat.eval.chat_metrics import aggregate_chat, score_chat_answer
from delta_chat.eval.dataset import default_dataset_dir, load_cases
from delta_chat.eval.metrics import match_deltas, merge_delta_metrics
from delta_chat.eval.models import (
    EvalCase,
    EvalCaseResult,
    FailureRow,
    Scorecard,
)
from delta_chat.ports.llm import LLMProvider, LLMProviderName
from delta_chat.services.chat import RetrievalIndex
from delta_chat.services.chat.grounded import GroundedChatService
from delta_chat.services.delta import AlignmentEngine, DeltaEngine, DeltaReportGenerator


class ScriptedEvalLLM(LLMProvider):
    """Deterministic LLM that pops scripted responses in order."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    @property
    def name(self) -> LLMProviderName:
        return LLMProviderName.OPENAI

    @property
    def default_model(self) -> str:
        return "eval-scripted"

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if not self._responses:
            content = "I could not find supporting evidence."
        else:
            content = self._responses.pop(0)
        return LLMResponse(
            content=content,
            model=self.default_model,
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            estimated_cost_usd=0.0,
        )


def _predict_deltas(case: EvalCase) -> DeltaResult:
    alignment = AlignmentEngine().align(case.base, case.revised)
    return DeltaEngine().compute(alignment, base=case.base, revised=case.revised)


def _build_index(case: EvalCase, delta_result: DeltaResult) -> RetrievalIndex:
    report = DeltaReportGenerator().generate(delta_result)
    dims = 64
    index = RetrievalIndex(
        embedder=HashingEmbeddingProvider(dimensions=dims),
        store=FaissVectorStore(dimensions=dims),
    )
    index.index_pair(case.base, case.revised, report)
    return index


def evaluate_case(case: EvalCase) -> EvalCaseResult:
    started = time.perf_counter()
    delta_result = _predict_deltas(case)
    delta_metrics = match_deltas(case.expected_deltas, delta_result.deltas)

    chat_results = []
    if case.qa:
        index = _build_index(case, delta_result)
        # One scripted response per QA item (order preserved).
        llm = ScriptedEvalLLM([q.scripted_llm_response for q in case.qa])
        chat = GroundedChatService(index, llm, min_score=0.0, doc_k=6, delta_k=4)
        for qa in case.qa:
            answer = chat.ask(qa.question)
            chat_results.append(score_chat_answer(qa, answer))

    chat_metrics = aggregate_chat(chat_results)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    return EvalCaseResult(
        case_id=case.case_id,
        description=case.description,
        delta=delta_metrics,
        chat=chat_metrics,
        predicted_delta_count=len(delta_result.deltas),
        latency_ms=latency_ms,
    )


def _collect_failures(cases: list[EvalCase], results: list[EvalCaseResult]) -> list[FailureRow]:
    by_id = {c.case_id: c for c in cases}
    rows: list[FailureRow] = []
    for result in results:
        case = by_id[result.case_id]
        gold_by_id = {g.id: g for g in case.expected_deltas}
        for gold_id in result.delta.false_negative_ids:
            g = gold_by_id.get(gold_id)
            rows.append(
                FailureRow(
                    case_id=result.case_id,
                    category="delta_fn",
                    item_id=gold_id,
                    detail=(g.notes if g and g.notes else "expected delta not matched"),
                    known_hard=bool(g.known_hard) if g else False,
                )
            )
        for pred_id in result.delta.false_positive_ids:
            rows.append(
                FailureRow(
                    case_id=result.case_id,
                    category="delta_fp",
                    item_id=pred_id,
                    detail="predicted delta with no gold match",
                )
            )
        for q in result.chat.questions:
            if q.correctness < 1.0:
                rows.append(
                    FailureRow(
                        case_id=result.case_id,
                        category="chat_correctness",
                        item_id=q.qa_id,
                        detail=q.failure_reason or "incorrect answer",
                    )
                )
            elif q.groundedness < 1.0:
                rows.append(
                    FailureRow(
                        case_id=result.case_id,
                        category="chat_groundedness",
                        item_id=q.qa_id,
                        detail=q.failure_reason or "ungrounded",
                    )
                )
            elif q.citation_accuracy < 1.0:
                rows.append(
                    FailureRow(
                        case_id=result.case_id,
                        category="chat_citation",
                        item_id=q.qa_id,
                        detail=f"citation_accuracy={q.citation_accuracy}",
                    )
                )
    return rows


def run_eval(dataset_dir: Path | str | None = None) -> Scorecard:
    root = Path(dataset_dir) if dataset_dir else default_dataset_dir()
    cases = load_cases(root)
    results = [evaluate_case(c) for c in cases]
    delta = merge_delta_metrics([r.delta for r in results])
    all_q = [q for r in results for q in r.chat.questions]
    chat = aggregate_chat(all_q)
    failures = _collect_failures(cases, results)
    notes = [
        "Offline mode: AlignmentEngine + DeltaEngine + scripted LLM (no API key).",
        "Delta match threshold=0.55 (kind required; type/page/text soft).",
        "Comparable across runs: same dataset + hashing embeddings + scripted answers.",
    ]
    known = sum(1 for f in failures if f.known_hard)
    if known:
        notes.append(f"{known} failure(s) marked known_hard (accepted limitations).")
    return Scorecard(
        dataset_dir=str(root.resolve()),
        n_cases=len(cases),
        delta=delta,
        chat=chat,
        cases=results,
        failures=failures,
        notes=notes,
    )
