"""Unit tests for evaluation harness metrics and runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_chat.domain.delta import Delta
from delta_chat.domain.enums import ChangeKind, DeltaType
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.eval.chat_metrics import score_chat_answer
from delta_chat.eval.dataset import load_cases
from delta_chat.eval.metrics import match_deltas, pair_score
from delta_chat.eval.models import ExpectedDelta, ExpectedQA
from delta_chat.eval.runner import evaluate_case, run_eval
from delta_chat.eval.scorecard import format_scorecard
from delta_chat.domain.chat import Citation, GroundedAnswer
from delta_chat.domain.enums import CitationSource
from delta_chat.services.chat.grounded import UNSUPPORTED_MESSAGE


def _bbox() -> BBox:
    return BBox(x0=0, y0=0, x1=10, y1=10, unit=CoordinateUnit.POINT)


def test_pair_score_requires_kind_match() -> None:
    gold = ExpectedDelta(
        id="g1",
        kind=ChangeKind.ADDED,
        type=DeltaType.TEXT,
        new_value="RV-10",
    )
    pred = Delta(
        id="p1",
        type=DeltaType.TEXT,
        kind=ChangeKind.REMOVED,
        page=1,
        old_value="RV-10",
        confidence=0.9,
        description="x",
    )
    assert pair_score(gold, pred) == 0.0


def test_match_deltas_perfect() -> None:
    gold = [
        ExpectedDelta(
            id="g1",
            kind=ChangeKind.MODIFIED,
            type=DeltaType.DIMENSION,
            old_value="Clearance 12 mm",
            new_value="Clearance 15 mm",
        )
    ]
    pred = [
        Delta(
            id="delta-1",
            type=DeltaType.DIMENSION,
            kind=ChangeKind.MODIFIED,
            page=1,
            bbox=_bbox(),
            old_value="Clearance 12 mm",
            new_value="Clearance 15 mm",
            confidence=0.9,
            description="Modified dimension",
        )
    ]
    m = match_deltas(gold, pred)
    assert m.true_positives == 1
    assert m.false_positives == 0
    assert m.false_negatives == 0
    assert m.f1 == 1.0


def test_chat_refusal_scoring() -> None:
    gold = ExpectedQA(
        id="q1",
        question="paint color?",
        must_refuse=True,
        scripted_llm_response=UNSUPPORTED_MESSAGE,
    )
    answer = GroundedAnswer(
        answer=UNSUPPORTED_MESSAGE,
        grounded=False,
        refusal_reason="no_evidence",
    )
    scored = score_chat_answer(gold, answer)
    assert scored.correctness == 1.0
    assert scored.groundedness == 1.0
    assert scored.citation_accuracy == 1.0


def test_chat_citation_scoring() -> None:
    gold = ExpectedQA(
        id="q1",
        question="tag?",
        expected_answer_contains=["PT-202"],
        expected_citation_sources=[CitationSource.DELTA_REPORT],
        scripted_llm_response="x",
    )
    answer = GroundedAnswer(
        answer="Changed to PT-202 [1].",
        grounded=True,
        citations=[
            Citation(
                source=CitationSource.DELTA_REPORT,
                excerpt="PT-101 → PT-202",
            )
        ],
    )
    scored = score_chat_answer(gold, answer)
    assert scored.correctness == 1.0
    assert scored.groundedness == 1.0
    assert scored.citation_accuracy == 1.0


def test_load_shipped_dataset() -> None:
    cases = load_cases()
    assert len(cases) >= 2
    ids = {c.case_id for c in cases}
    assert "pump_sheet_rev" in ids
    assert "transmitter_retag" in ids


def test_evaluate_case_smoke() -> None:
    case = next(c for c in load_cases() if c.case_id == "transmitter_retag")
    result = evaluate_case(case)
    assert result.delta.f1 == 1.0
    assert result.chat.correctness == 1.0


def test_run_eval_scorecard(tmp_path: Path) -> None:
    scorecard = run_eval()
    text = format_scorecard(scorecard)
    assert "Precision" in text
    assert "F1" in text
    assert "Citation accuracy" in text
    assert scorecard.n_cases >= 2
    assert scorecard.delta.f1 >= 0.9


@pytest.mark.parametrize("case_id", ["pump_sheet_rev", "transmitter_retag"])
def test_cases_have_qa(case_id: str) -> None:
    case = next(c for c in load_cases() if c.case_id == case_id)
    assert case.expected_deltas
    assert case.qa
