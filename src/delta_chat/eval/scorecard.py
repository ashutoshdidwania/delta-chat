"""Pretty-print and persist evaluation scorecards."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from delta_chat.eval.models import Scorecard


def format_scorecard(scorecard: Scorecard) -> str:
    d = scorecard.delta
    c = scorecard.chat
    lines = [
        "",
        "╔══════════════════════════════════════════════════════════╗",
        "║           Delta-Chat Evaluation Scorecard                ║",
        "╚══════════════════════════════════════════════════════════╝",
        f"Generated: {scorecard.generated_at.isoformat()}",
        f"Dataset:   {scorecard.dataset_dir}",
        f"Cases:     {scorecard.n_cases}",
        "",
        "── Delta detection ─────────────────────────────────────────",
        f"  Precision: {d.precision:.4f}",
        f"  Recall:    {d.recall:.4f}",
        f"  F1:        {d.f1:.4f}",
        f"  TP={d.true_positives}  FP={d.false_positives}  FN={d.false_negatives}",
        "",
        "── Grounded chat ───────────────────────────────────────────",
        f"  Questions:          {c.n_questions}",
        f"  Correctness:        {c.correctness:.4f}",
        f"  Groundedness:       {c.groundedness:.4f}",
        f"  Citation accuracy:  {c.citation_accuracy:.4f}",
        "",
        "── Per-case ────────────────────────────────────────────────",
    ]
    for case in scorecard.cases:
        lines.append(
            f"  {case.case_id:28s}  "
            f"delta_f1={case.delta.f1:.3f}  "
            f"chat_corr={case.chat.correctness:.3f}  "
            f"ground={case.chat.groundedness:.3f}  "
            f"cite={case.chat.citation_accuracy:.3f}  "
            f"pred_deltas={case.predicted_delta_count}  "
            f"{case.latency_ms:.0f}ms"
        )
        if case.description:
            lines.append(f"    {case.description}")

    lines.append("")
    lines.append("── Failures (candid) ───────────────────────────────────────")
    if not scorecard.failures:
        lines.append("  (none)")
    else:
        for row in scorecard.failures:
            flag = " [known_hard]" if row.known_hard else ""
            lines.append(
                f"  [{row.category}] {row.case_id}/{row.item_id}: {row.detail}{flag}"
            )

    if scorecard.notes:
        lines.append("")
        lines.append("── Notes ───────────────────────────────────────────────────")
        for note in scorecard.notes:
            lines.append(f"  • {note}")

    lines.append("")
    return "\n".join(lines)


def write_scorecard(
    scorecard: Scorecard,
    *,
    output_dir: Path | str | None = None,
) -> Path:
    out = Path(output_dir) if output_dir else Path("eval/results")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"scorecard-{stamp}.json"
    path.write_text(
        json.dumps(scorecard.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    latest = out / "scorecard-latest.json"
    latest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    text_path = out / "scorecard-latest.txt"
    text_path.write_text(format_scorecard(scorecard), encoding="utf-8")
    return path
