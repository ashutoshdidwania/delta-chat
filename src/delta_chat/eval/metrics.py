"""Delta matching + precision / recall / F1."""

from __future__ import annotations

from rapidfuzz import fuzz

from delta_chat.domain.delta import Delta
from delta_chat.eval.models import DeltaMatchDetail, DeltaMetrics, ExpectedDelta


def _norm(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.lower().split())


def pair_score(gold: ExpectedDelta, pred: Delta) -> float:
    """
    Similarity in [0, 1] between a gold label and a predicted delta.

    Kind is required (hard gate). Type/page/text contribute soft score.
    """
    if gold.kind is not pred.kind:
        return 0.0

    score = 0.35  # kind match (required)
    if gold.type is pred.type:
        score += 0.15
    else:
        score -= 0.05
    if gold.page == pred.page:
        score += 0.10

    text_parts: list[float] = []
    if gold.old_value or pred.old_value:
        text_parts.append(
            fuzz.token_set_ratio(_norm(gold.old_value), _norm(pred.old_value)) / 100.0
        )
    if gold.new_value or pred.new_value:
        text_parts.append(
            fuzz.token_set_ratio(_norm(gold.new_value), _norm(pred.new_value)) / 100.0
        )
    if gold.match_tokens:
        blob = _norm(
            " ".join(
                filter(
                    None,
                    [pred.old_value, pred.new_value, pred.description],
                )
            )
        )
        hits = sum(1 for tok in gold.match_tokens if _norm(tok) in blob)
        text_parts.append(hits / max(len(gold.match_tokens), 1))

    if text_parts:
        text_score = sum(text_parts) / len(text_parts)
        # Require some textual evidence — kind+type alone must not pass threshold.
        if text_score < 0.35:
            return min(score + 0.10 * text_score, 0.50)
        score += 0.40 * text_score
    else:
        score += 0.05

    return min(score, 1.0)


def match_deltas(
    gold: list[ExpectedDelta],
    predicted: list[Delta],
    *,
    threshold: float = 0.55,
) -> DeltaMetrics:
    """
    Greedy 1:1 matching of predicted deltas to gold labels.

    Returns aggregate precision / recall / F1 plus match details.
    """
    remaining_pred = set(range(len(predicted)))
    matches: list[DeltaMatchDetail] = []
    tp = 0
    fn_ids: list[str] = []

    # Score all pairs, assign greedily by score desc
    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold):
        for pi in remaining_pred:
            s = pair_score(g, predicted[pi])
            if s >= threshold:
                candidates.append((s, gi, pi))
    candidates.sort(reverse=True, key=lambda t: t[0])

    used_gold: set[int] = set()
    used_pred: set[int] = set()
    assigned: dict[int, tuple[int, float]] = {}

    for score, gi, pi in candidates:
        if gi in used_gold or pi in used_pred:
            continue
        used_gold.add(gi)
        used_pred.add(pi)
        assigned[gi] = (pi, score)

    for gi, g in enumerate(gold):
        if gi in assigned:
            pi, score = assigned[gi]
            tp += 1
            matches.append(
                DeltaMatchDetail(
                    gold_id=g.id,
                    predicted_id=predicted[pi].id,
                    score=round(score, 4),
                    status="tp",
                )
            )
        else:
            fn_ids.append(g.id)
            matches.append(
                DeltaMatchDetail(
                    gold_id=g.id,
                    predicted_id=None,
                    score=0.0,
                    status="fn",
                    notes=g.notes or ("known hard case" if g.known_hard else "unmatched"),
                )
            )

    fp_ids = [predicted[i].id for i in range(len(predicted)) if i not in used_pred]
    fp = len(fp_ids)
    fn = len(fn_ids)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return DeltaMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        matches=matches,
        false_positive_ids=fp_ids,
        false_negative_ids=fn_ids,
    )


def merge_delta_metrics(parts: list[DeltaMetrics]) -> DeltaMetrics:
    tp = sum(p.true_positives for p in parts)
    fp = sum(p.false_positives for p in parts)
    fn = sum(p.false_negatives for p in parts)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    matches: list[DeltaMatchDetail] = []
    fp_ids: list[str] = []
    fn_ids: list[str] = []
    for p in parts:
        matches.extend(p.matches)
        fp_ids.extend(p.false_positive_ids)
        fn_ids.extend(p.false_negative_ids)
    return DeltaMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        matches=matches,
        false_positive_ids=fp_ids,
        false_negative_ids=fn_ids,
    )
