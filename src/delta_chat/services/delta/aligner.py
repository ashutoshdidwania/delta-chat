"""RapidFuzz-based content alignment between two canonical documents.

Matching is bipartite and similarity-driven — not a line-oriented string diff.

For each candidate pair we score:
  * text similarity  (RapidFuzz token_set_ratio / WRatio blend)
  * spatial similarity (bbox IoU + center proximity, same-page aware)

Greedy assignment then classifies each pair as identical / modified / moved /
moved+modified, with unmatched base→deleted and unmatched revised→added.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from delta_chat.domain.delta import Alignment, AlignmentResult
from delta_chat.domain.document import CanonicalDocument
from delta_chat.domain.enums import AlignmentStatus, MatchKind
from delta_chat.domain.geometry import BBox
from delta_chat.ports.delta import ContentAligner

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class _TextUnit:
    element_id: str
    page: int
    text: str
    normalized: str
    bbox: BBox | None
    role: str


@dataclass(frozen=True)
class _Candidate:
    base_idx: int
    revised_idx: int
    text_sim: float
    spatial_sim: float
    combined: float
    same_page: bool


class RapidFuzzContentAligner(ContentAligner):
    """
    Align text blocks across revisions using RapidFuzz + spatial cues.

    Parameters tune the decision boundaries; defaults are deliberately
    conservative so weak fuzzy matches are not forced into pairings.
    """

    def __init__(
        self,
        *,
        text_weight: float = 0.75,
        spatial_weight: float = 0.25,
        match_threshold: float = 0.55,
        identical_text_threshold: float = 0.97,
        modify_text_threshold: float = 0.55,
        moved_spatial_threshold: float = 0.45,
        page_mismatch_spatial_penalty: float = 0.15,
        logger_: logging.Logger | None = None,
    ) -> None:
        if not math.isclose(text_weight + spatial_weight, 1.0, abs_tol=1e-6):
            raise ValueError("text_weight + spatial_weight must equal 1.0")
        self._text_w = text_weight
        self._spatial_w = spatial_weight
        self._match_threshold = match_threshold
        self._identical_text = identical_text_threshold
        self._modify_text = modify_text_threshold
        self._moved_spatial = moved_spatial_threshold
        self._page_penalty = page_mismatch_spatial_penalty
        self._log = logger_ or logger

    def align(
        self,
        base: CanonicalDocument,
        revised: CanonicalDocument,
    ) -> list[Alignment]:
        return self.align_documents(base, revised).alignments

    def align_documents(
        self,
        base: CanonicalDocument,
        revised: CanonicalDocument,
    ) -> AlignmentResult:
        base_units = _extract_text_units(base)
        revised_units = _extract_text_units(revised)
        self._log.info(
            "align.start",
            extra={
                "base_pid": base.pid,
                "revised_pid": revised.pid,
                "base_units": len(base_units),
                "revised_units": len(revised_units),
            },
        )

        candidates = self._build_candidates(base_units, revised_units)
        matches, second_best = self._greedy_match(candidates, len(base_units), len(revised_units))

        alignments: list[Alignment] = []
        matched_base: set[int] = set()
        matched_revised: set[int] = set()

        for base_idx, revised_idx, cand in matches:
            matched_base.add(base_idx)
            matched_revised.add(revised_idx)
            bu, ru = base_units[base_idx], revised_units[revised_idx]
            kind = self._classify_match(cand, bu.normalized, ru.normalized)
            confidence = self._confidence(
                cand,
                second_best.get((base_idx, revised_idx), 0.0),
            )
            alignments.append(
                Alignment(
                    status=AlignmentStatus.MATCHED,
                    match_kind=kind,
                    base_element_id=bu.element_id,
                    revised_element_id=ru.element_id,
                    score=round(cand.combined, 4),
                    confidence=round(confidence, 4),
                    text_similarity=round(cand.text_sim, 4),
                    spatial_similarity=round(cand.spatial_sim, 4),
                    base_page=bu.page,
                    revised_page=ru.page,
                    base_text=bu.text,
                    revised_text=ru.text,
                    base_bbox=bu.bbox,
                    revised_bbox=ru.bbox,
                    evidence={
                        "same_page": cand.same_page,
                        "scorer": "rapidfuzz",
                        "base_role": bu.role,
                        "revised_role": ru.role,
                        "second_best_combined": round(
                            second_best.get((base_idx, revised_idx), 0.0), 4
                        ),
                    },
                )
            )

        for idx, bu in enumerate(base_units):
            if idx in matched_base:
                continue
            alignments.append(
                Alignment(
                    status=AlignmentStatus.BASE_ONLY,
                    match_kind=MatchKind.DELETED,
                    base_element_id=bu.element_id,
                    score=0.0,
                    confidence=self._unmatched_confidence(bu, revised_units),
                    text_similarity=0.0,
                    spatial_similarity=0.0,
                    base_page=bu.page,
                    base_text=bu.text,
                    base_bbox=bu.bbox,
                    evidence={"scorer": "rapidfuzz", "base_role": bu.role},
                )
            )

        for idx, ru in enumerate(revised_units):
            if idx in matched_revised:
                continue
            alignments.append(
                Alignment(
                    status=AlignmentStatus.REVISED_ONLY,
                    match_kind=MatchKind.ADDED,
                    revised_element_id=ru.element_id,
                    score=0.0,
                    confidence=self._unmatched_confidence(ru, base_units),
                    text_similarity=0.0,
                    spatial_similarity=0.0,
                    revised_page=ru.page,
                    revised_text=ru.text,
                    revised_bbox=ru.bbox,
                    evidence={"scorer": "rapidfuzz", "revised_role": ru.role},
                )
            )

        stats = _stats(alignments, len(base_units), len(revised_units))
        self._log.info(
            "align.done",
            extra={"base_pid": base.pid, "revised_pid": revised.pid, **stats},
        )
        return AlignmentResult(
            base_pid=base.pid,
            revised_pid=revised.pid,
            alignments=alignments,
            stats=stats,
        )

    # ------------------------------------------------------------------
    # Scoring / matching
    # ------------------------------------------------------------------

    def _build_candidates(
        self,
        base_units: list[_TextUnit],
        revised_units: list[_TextUnit],
    ) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        for i, bu in enumerate(base_units):
            for j, ru in enumerate(revised_units):
                text_sim = _text_similarity(bu.normalized, ru.normalized)
                same_page = bu.page == ru.page
                spatial_sim = _spatial_similarity(bu.bbox, ru.bbox, same_page=same_page)
                if not same_page:
                    spatial_sim = max(0.0, spatial_sim - self._page_penalty)
                combined = self._text_w * text_sim + self._spatial_w * spatial_sim
                # Skip hopeless pairs early — keeps assignment O(k log k) small.
                if text_sim < (self._modify_text * 0.5) and combined < self._match_threshold:
                    continue
                candidates.append(
                    _Candidate(
                        base_idx=i,
                        revised_idx=j,
                        text_sim=text_sim,
                        spatial_sim=spatial_sim,
                        combined=combined,
                        same_page=same_page,
                    )
                )
        candidates.sort(key=lambda c: c.combined, reverse=True)
        return candidates

    def _greedy_match(
        self,
        candidates: list[_Candidate],
        n_base: int,
        n_revised: int,
    ) -> tuple[list[tuple[int, int, _Candidate]], dict[tuple[int, int], float]]:
        used_base: set[int] = set()
        used_revised: set[int] = set()
        matches: list[tuple[int, int, _Candidate]] = []
        # Track best rejected competitor for confidence margins.
        best_alt: dict[int, float] = {i: 0.0 for i in range(n_base)}
        best_alt_rev: dict[int, float] = {j: 0.0 for j in range(n_revised)}
        second_best: dict[tuple[int, int], float] = {}

        for cand in candidates:
            i, j = cand.base_idx, cand.revised_idx
            if i in used_base or j in used_revised:
                if i in used_base:
                    best_alt[i] = max(best_alt[i], cand.combined)
                if j in used_revised:
                    best_alt_rev[j] = max(best_alt_rev[j], cand.combined)
                continue
            if cand.combined < self._match_threshold:
                continue
            if cand.text_sim < self._modify_text:
                # Never pair on spatial alone — text must clear the modify floor.
                continue
            used_base.add(i)
            used_revised.add(j)
            matches.append((i, j, cand))

        for i, j, cand in matches:
            second_best[(i, j)] = max(best_alt[i], best_alt_rev[j])

        return matches, second_best

    def _classify_match(
        self,
        cand: _Candidate,
        base_normalized: str,
        revised_normalized: str,
    ) -> MatchKind:
        # IDENTICAL requires exact normalized equality — high fuzzy scores alone
        # (e.g. PT-101 vs PT-101A ≈ 0.985) must still surface as MODIFIED.
        exact = base_normalized == revised_normalized
        text_ok_identical = exact
        text_ok_modified = cand.text_sim >= self._modify_text
        spatial_stable = cand.spatial_sim >= self._moved_spatial and cand.same_page

        if text_ok_identical and spatial_stable:
            return MatchKind.IDENTICAL
        if text_ok_identical and not spatial_stable:
            return MatchKind.MOVED
        if text_ok_modified and spatial_stable:
            return MatchKind.MODIFIED
        if text_ok_modified and not spatial_stable:
            return MatchKind.MOVED_AND_MODIFIED
        if spatial_stable:
            return MatchKind.MODIFIED
        return MatchKind.MOVED_AND_MODIFIED

    def _confidence(self, cand: _Candidate, second_best: float) -> float:
        """Higher when the chosen pair dominates alternatives and scores well."""
        margin = max(0.0, cand.combined - second_best)
        # Map margin∈[0,1] and combined∈[0,1] into confidence.
        raw = 0.65 * cand.combined + 0.35 * min(1.0, margin / 0.25)
        return max(0.0, min(1.0, raw))

    def _unmatched_confidence(
        self,
        unit: _TextUnit,
        others: list[_TextUnit],
    ) -> float:
        """
        Confidence that a unit is truly added/deleted (not a missed match).

        High when no near-text neighbors exist on the other side.
        """
        if not others:
            return 0.95
        best = max(_text_similarity(unit.normalized, o.normalized) for o in others)
        # If something similar exists but wasn't matched, confidence drops.
        return round(max(0.35, min(0.95, 1.0 - best)), 4)


class AlignmentEngine:
    """
    Facade used by services / API.

    Depends on the ``ContentAligner`` port so scoring strategies stay swappable.
    """

    def __init__(
        self,
        aligner: ContentAligner | None = None,
        *,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._aligner = aligner or RapidFuzzContentAligner(logger_=logger_)
        self._log = logger_ or logger

    def align(
        self,
        base: CanonicalDocument,
        revised: CanonicalDocument,
    ) -> AlignmentResult:
        if isinstance(self._aligner, RapidFuzzContentAligner):
            return self._aligner.align_documents(base, revised)
        alignments = self._aligner.align(base, revised)
        return AlignmentResult(
            base_pid=base.pid,
            revised_pid=revised.pid,
            alignments=alignments,
            stats=_stats(alignments, 0, 0),
        )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _extract_text_units(doc: CanonicalDocument) -> list[_TextUnit]:
    units: list[_TextUnit] = []
    for page in doc.pages:
        for block in page.text_blocks:
            text = block.text or ""
            if not text.strip():
                continue
            units.append(
                _TextUnit(
                    element_id=block.block_id,
                    page=page.page_number,
                    text=text,
                    normalized=_normalize_text(text),
                    bbox=block.bbox,
                    role=block.role.value if hasattr(block.role, "value") else str(block.role),
                )
            )
    return units


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _text_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # Blend token-set (order-insensitive) with WRatio (general fuzzy).
    token = fuzz.token_set_ratio(a, b) / 100.0
    wratio = fuzz.WRatio(a, b) / 100.0
    partial = fuzz.partial_ratio(a, b) / 100.0
    return max(0.0, min(1.0, 0.5 * token + 0.35 * wratio + 0.15 * partial))


def _spatial_similarity(
    a: BBox | None,
    b: BBox | None,
    *,
    same_page: bool,
) -> float:
    if a is None or b is None:
        return 0.5 if same_page else 0.2
    iou = a.iou(b)
    # Normalized center distance relative to average box diagonal.
    ca, cb = a.center(), b.center()
    dist = math.hypot(ca.x - cb.x, ca.y - cb.y)
    diag = max(1e-6, (math.hypot(a.width, a.height) + math.hypot(b.width, b.height)) / 2.0)
    proximity = max(0.0, 1.0 - dist / (diag * 3.0))
    return max(0.0, min(1.0, 0.6 * iou + 0.4 * proximity))


def _stats(
    alignments: list[Alignment],
    n_base: int,
    n_revised: int,
) -> dict[str, float | int]:
    counts = {kind.value: 0 for kind in MatchKind}
    confidences: list[float] = []
    for a in alignments:
        counts[a.match_kind.value] = counts.get(a.match_kind.value, 0) + 1
        confidences.append(a.confidence)
    return {
        "base_units": n_base,
        "revised_units": n_revised,
        "alignments": len(alignments),
        "matched": sum(1 for a in alignments if a.status is AlignmentStatus.MATCHED),
        "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        **counts,
    }
