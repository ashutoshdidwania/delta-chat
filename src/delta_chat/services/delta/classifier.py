"""Deterministic change classifier + confidence scorer for the delta engine."""

from __future__ import annotations

import logging
import re
from typing import Any

from delta_chat.domain.delta import Alignment, Delta
from delta_chat.domain.document import CanonicalDocument, TextBlock, TextRole
from delta_chat.domain.enums import ChangeKind, DeltaType, MatchKind
from delta_chat.domain.geometry import BBox
from delta_chat.ports.delta import ChangeClassifier, ConfidenceScorer

logger = logging.getLogger(__name__)

_DIM_RE = re.compile(
    r"(\d+(\.\d+)?\s*(mm|cm|m|in|ft|\"|°|deg)\b)|(\b\d+(\.\d+)?\s*x\s*\d+)",
    re.I,
)
_NOTE_RE = re.compile(r"^(note|n\.b\.|warning|caution|remark)\b", re.I)
_TABLE_RE = re.compile(r"\|.+\||\t.+\t", re.I)


class RuleBasedChangeClassifier(ChangeClassifier):
    """
    Map alignment match kinds → ``Delta`` objects.

    Identical alignments are skipped (not meaningful changes).
    Content ``type`` is resolved from document roles when available,
    otherwise inferred from text heuristics (NOTE / DIMENSION / TABLE / TEXT).
    """

    def __init__(self, *, logger_: logging.Logger | None = None) -> None:
        self._log = logger_ or logger

    def classify(
        self,
        alignments: list[Alignment],
        base: CanonicalDocument | None = None,
        revised: CanonicalDocument | None = None,
    ) -> list[Delta]:
        base_index = _index_text_blocks(base)
        revised_index = _index_text_blocks(revised)
        geometry_ids = _geometry_ids(base) | _geometry_ids(revised)

        deltas: list[Delta] = []
        seq = 0
        for alignment in alignments:
            if alignment.match_kind is MatchKind.IDENTICAL:
                continue
            kind = _match_kind_to_change_kind(alignment.match_kind)
            if kind is None:
                continue
            seq += 1
            delta_type = _resolve_delta_type(
                alignment,
                base_index=base_index,
                revised_index=revised_index,
                geometry_ids=geometry_ids,
            )
            page = _resolve_page(alignment, kind)
            bbox = _resolve_bbox(alignment, kind)
            old_value = alignment.base_text
            new_value = alignment.revised_text
            description = _build_description(kind, delta_type, old_value, new_value, alignment)
            deltas.append(
                Delta(
                    id=f"delta-{seq:04d}",
                    type=delta_type,
                    kind=kind,
                    page=page,
                    bbox=bbox,
                    old_value=old_value,
                    new_value=new_value,
                    confidence=float(alignment.confidence),
                    description=description,
                    base_element_id=alignment.base_element_id,
                    revised_element_id=alignment.revised_element_id,
                    attributes={
                        "match_kind": alignment.match_kind.value,
                        "text_similarity": alignment.text_similarity,
                        "spatial_similarity": alignment.spatial_similarity,
                        "alignment_score": alignment.score,
                        "also_moved": alignment.match_kind is MatchKind.MOVED_AND_MODIFIED,
                        **(alignment.evidence or {}),
                    },
                )
            )

        self._log.info(
            "classify.done",
            extra={"deltas": len(deltas), "alignments_in": len(alignments)},
        )
        return deltas


class AlignmentConfidenceScorer(ConfidenceScorer):
    """
    Refine delta confidence using alignment evidence + type priors.

    Starts from alignment confidence, then nudges by similarity margins and
    content-type reliability (native text > inferred table, etc.).
    """

    _TYPE_PRIOR = {
        DeltaType.TEXT: 1.0,
        DeltaType.NOTE: 0.98,
        DeltaType.DIMENSION: 0.97,
        DeltaType.TABLE: 0.9,
        DeltaType.GEOMETRY: 0.85,
    }

    def score(self, delta: Delta, evidence: dict[str, Any]) -> float:
        base = float(evidence.get("alignment_confidence", delta.confidence))
        text_sim = float(evidence.get("text_similarity", delta.attributes.get("text_similarity", 0.0)))
        spatial_sim = float(
            evidence.get("spatial_similarity", delta.attributes.get("spatial_similarity", 0.0))
        )
        prior = self._TYPE_PRIOR.get(delta.type, 0.9)

        if delta.kind is ChangeKind.ADDED or delta.kind is ChangeKind.REMOVED:
            # Unmatched: trust alignment's unmatched confidence.
            refined = 0.75 * base + 0.25 * prior
        elif delta.kind is ChangeKind.MOVED:
            refined = 0.55 * base + 0.35 * text_sim + 0.10 * (1.0 - spatial_sim)
        elif delta.kind is ChangeKind.MODIFIED:
            # Mid text similarity with stable location is a strong modify signal.
            modify_signal = 1.0 - abs(text_sim - 0.75)
            refined = 0.5 * base + 0.3 * max(0.0, modify_signal) + 0.2 * spatial_sim
        else:
            refined = base

        refined *= prior
        return round(max(0.0, min(1.0, refined)), 4)


def _match_kind_to_change_kind(match_kind: MatchKind) -> ChangeKind | None:
    mapping = {
        MatchKind.ADDED: ChangeKind.ADDED,
        MatchKind.DELETED: ChangeKind.REMOVED,
        MatchKind.MODIFIED: ChangeKind.MODIFIED,
        MatchKind.MOVED: ChangeKind.MOVED,
        MatchKind.MOVED_AND_MODIFIED: ChangeKind.MODIFIED,
        MatchKind.IDENTICAL: None,
    }
    return mapping.get(match_kind)


def _resolve_page(alignment: Alignment, kind: ChangeKind) -> int:
    if kind is ChangeKind.REMOVED:
        return int(alignment.base_page or alignment.revised_page or 1)
    if kind is ChangeKind.ADDED:
        return int(alignment.revised_page or alignment.base_page or 1)
    # Prefer revised location for moved/modified (where the change lands).
    return int(alignment.revised_page or alignment.base_page or 1)


def _resolve_bbox(alignment: Alignment, kind: ChangeKind) -> BBox | None:
    if kind is ChangeKind.REMOVED:
        return alignment.base_bbox or alignment.revised_bbox
    if kind is ChangeKind.ADDED:
        return alignment.revised_bbox or alignment.base_bbox
    return alignment.revised_bbox or alignment.base_bbox


def _resolve_delta_type(
    alignment: Alignment,
    *,
    base_index: dict[str, TextBlock],
    revised_index: dict[str, TextBlock],
    geometry_ids: set[str],
) -> DeltaType:
    for eid in (alignment.base_element_id, alignment.revised_element_id):
        if eid and eid in geometry_ids:
            return DeltaType.GEOMETRY

    for eid, index in (
        (alignment.revised_element_id, revised_index),
        (alignment.base_element_id, base_index),
    ):
        if eid and eid in index:
            mapped = _role_to_delta_type(index[eid].role)
            if mapped is not None:
                return mapped

    # Evidence roles from aligner
    for key in ("revised_role", "base_role"):
        role = (alignment.evidence or {}).get(key)
        if role:
            mapped = _role_string_to_delta_type(str(role))
            if mapped is not DeltaType.TEXT:
                return mapped

    text = " ".join(
        part for part in (alignment.revised_text, alignment.base_text) if part
    )
    return _infer_type_from_text(text)


def _role_to_delta_type(role: TextRole) -> DeltaType | None:
    mapping = {
        TextRole.NOTE: DeltaType.NOTE,
        TextRole.DIMENSION: DeltaType.DIMENSION,
        TextRole.TABLE_CELL: DeltaType.TABLE,
        TextRole.TITLE: DeltaType.TEXT,
        TextRole.HEADING: DeltaType.TEXT,
        TextRole.PARAGRAPH: DeltaType.TEXT,
        TextRole.LABEL: DeltaType.TEXT,
        TextRole.CAPTION: DeltaType.TEXT,
        TextRole.PLAIN: None,
        TextRole.OTHER: None,
    }
    return mapping.get(role)


def _role_string_to_delta_type(role: str) -> DeltaType:
    normalized = role.strip().lower()
    mapping = {
        "note": DeltaType.NOTE,
        "dimension": DeltaType.DIMENSION,
        "table_cell": DeltaType.TABLE,
        "table": DeltaType.TABLE,
        "geometry": DeltaType.GEOMETRY,
    }
    return mapping.get(normalized, DeltaType.TEXT)


def _infer_type_from_text(text: str) -> DeltaType:
    stripped = text.strip()
    if not stripped:
        return DeltaType.TEXT
    if _NOTE_RE.match(stripped):
        return DeltaType.NOTE
    if _DIM_RE.search(stripped):
        return DeltaType.DIMENSION
    if _TABLE_RE.search(stripped):
        return DeltaType.TABLE
    return DeltaType.TEXT


def _build_description(
    kind: ChangeKind,
    delta_type: DeltaType,
    old_value: str | None,
    new_value: str | None,
    alignment: Alignment,
) -> str:
    label = delta_type.value
    if kind is ChangeKind.ADDED:
        return f"Added {label}: {_preview(new_value)}"
    if kind is ChangeKind.REMOVED:
        return f"Removed {label}: {_preview(old_value)}"
    if kind is ChangeKind.MOVED:
        pages = f"page {alignment.base_page} → {alignment.revised_page}"
        return f"Moved {label} ({pages}): {_preview(old_value or new_value)}"
    if alignment.match_kind is MatchKind.MOVED_AND_MODIFIED:
        return (
            f"Moved and modified {label}: "
            f"{_preview(old_value)} → {_preview(new_value)}"
        )
    return f"Modified {label}: {_preview(old_value)} → {_preview(new_value)}"


def _preview(value: str | None, limit: int = 80) -> str:
    if value is None:
        return "∅"
    compact = re.sub(r"\s+", " ", value).strip()
    if len(compact) <= limit:
        return f"“{compact}”"
    return f"“{compact[: limit - 1]}…”"


def _index_text_blocks(doc: CanonicalDocument | None) -> dict[str, TextBlock]:
    if doc is None:
        return {}
    out: dict[str, TextBlock] = {}
    for page in doc.pages:
        for block in page.text_blocks:
            out[block.block_id] = block
    return out


def _geometry_ids(doc: CanonicalDocument | None) -> set[str]:
    if doc is None:
        return set()
    ids: set[str] = set()
    for page in doc.pages:
        for geom in page.geometries:
            ids.add(geom.geometry_id)
    return ids
