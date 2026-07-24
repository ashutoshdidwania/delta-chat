"""Delta report generator — Markdown + JSON from ``DeltaResult``."""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from delta_chat.domain.delta import Delta, DeltaResult, DeltaSummaryCounts
from delta_chat.domain.enums import ChangeKind, DeltaType
from delta_chat.domain.geometry import BBox
from delta_chat.domain.report import ConfidenceSummary, DeltaReport, ReportSummary
from delta_chat.ports.report import ReportRenderer

logger = logging.getLogger(__name__)

REPORT_SCHEMA_VERSION = "1.0.0"

_KIND_ORDER = (ChangeKind.ADDED, ChangeKind.REMOVED, ChangeKind.MODIFIED, ChangeKind.MOVED)
_CONF_BANDS = (
    ("high (≥0.85)", 0.85, 1.01),
    ("medium (0.60–0.85)", 0.60, 0.85),
    ("low (<0.60)", 0.0, 0.60),
)


class MarkdownJsonReportRenderer(ReportRenderer):
    """
    Render a delta result as:

    * **Markdown** — executive summary, counts, confidence, page-grouped changes
    * **JSON** — same structure, machine-parseable for chat retrieval / eval
    """

    def __init__(
        self,
        *,
        title: str = "Document Delta Report",
        include_bbox: bool = True,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._title = title
        self._include_bbox = include_bbox
        self._log = logger_ or logger

    def render(self, delta: DeltaResult) -> DeltaReport:
        report_id = f"rpt-{uuid.uuid4().hex[:12]}"
        generated_at = datetime.now(timezone.utc).isoformat()

        by_page = _group_by_page(delta.deltas)
        confidence = _confidence_summary(delta.deltas)
        summary = _report_summary(delta, by_page, confidence)
        json_payload = _build_json_payload(
            delta=delta,
            report_id=report_id,
            generated_at=generated_at,
            summary=summary,
            confidence=confidence,
            by_page=by_page,
            include_bbox=self._include_bbox,
        )
        markdown = _build_markdown(
            title=self._title,
            delta=delta,
            report_id=report_id,
            generated_at=generated_at,
            summary=summary,
            confidence=confidence,
            by_page=by_page,
            include_bbox=self._include_bbox,
        )

        self._log.info(
            "report.render.done",
            extra={
                "report_id": report_id,
                "base_pid": delta.base_pid,
                "revised_pid": delta.revised_pid,
                "total": summary.total_changes,
                "pages": summary.pages_touched,
            },
        )
        return DeltaReport(
            base_pid=delta.base_pid,
            revised_pid=delta.revised_pid,
            result=delta,
            markdown=markdown,
            json_payload=json_payload,
            report_id=report_id,
            summary=summary,
            confidence=confidence,
        )


class DeltaReportGenerator:
    """Facade used by services / CLI — thin wrapper over ``ReportRenderer``."""

    def __init__(
        self,
        renderer: ReportRenderer | None = None,
        *,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._renderer = renderer or MarkdownJsonReportRenderer(logger_=logger_)

    def generate(self, delta: DeltaResult) -> DeltaReport:
        return self._renderer.render(delta)

    def generate_markdown(self, delta: DeltaResult) -> str:
        return self.generate(delta).markdown

    def generate_json(self, delta: DeltaResult) -> dict[str, Any]:
        return self.generate(delta).json_payload


# ------------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------------


def _group_by_page(deltas: list[Delta]) -> dict[int, list[Delta]]:
    grouped: dict[int, list[Delta]] = defaultdict(list)
    for d in deltas:
        grouped[d.page].append(d)
    for page in grouped:
        grouped[page].sort(key=lambda d: (_kind_rank(d.kind), d.id))
    return dict(sorted(grouped.items(), key=lambda kv: kv[0]))


def _kind_rank(kind: ChangeKind) -> int:
    try:
        return _KIND_ORDER.index(kind)
    except ValueError:
        return 99


def _confidence_summary(deltas: list[Delta]) -> ConfidenceSummary:
    if not deltas:
        return ConfidenceSummary(
            mean=0.0,
            min=None,
            max=None,
            count=0,
            by_band={label: 0 for label, _, _ in _CONF_BANDS},
            by_kind={},
            by_type={},
        )

    values = [d.confidence for d in deltas]
    by_band = {label: 0 for label, _, _ in _CONF_BANDS}
    for conf in values:
        for label, lo, hi in _CONF_BANDS:
            if lo <= conf < hi:
                by_band[label] += 1
                break

    by_kind: dict[str, list[float]] = defaultdict(list)
    by_type: dict[str, list[float]] = defaultdict(list)
    for d in deltas:
        by_kind[d.kind.value].append(d.confidence)
        by_type[d.type.value].append(d.confidence)

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return ConfidenceSummary(
        mean=round(sum(values) / len(values), 4),
        min=round(min(values), 4),
        max=round(max(values), 4),
        count=len(values),
        by_band=by_band,
        by_kind={k: _mean(v) for k, v in sorted(by_kind.items())},
        by_type={k: _mean(v) for k, v in sorted(by_type.items())},
    )


def _report_summary(
    delta: DeltaResult,
    by_page: dict[int, list[Delta]],
    confidence: ConfidenceSummary,
) -> ReportSummary:
    total = delta.counts.total
    high = confidence.by_band.get("high (≥0.85)", 0)
    low = confidence.by_band.get("low (<0.60)", 0)
    if total == 0:
        headline = "No meaningful changes detected between revisions."
    else:
        parts = []
        if delta.counts.added:
            parts.append(f"{delta.counts.added} added")
        if delta.counts.removed:
            parts.append(f"{delta.counts.removed} removed")
        if delta.counts.modified:
            parts.append(f"{delta.counts.modified} modified")
        if delta.counts.moved:
            parts.append(f"{delta.counts.moved} moved")
        detail = ", ".join(parts) if parts else f"{total} changes"
        headline = (
            f"Found {total} change{'s' if total != 1 else ''} "
            f"({detail}) across {len(by_page)} page{'s' if len(by_page) != 1 else ''}."
        )
    return ReportSummary(
        headline=headline,
        total_changes=total,
        pages_touched=len(by_page),
        high_confidence=high,
        low_confidence=low,
    )


# ------------------------------------------------------------------
# JSON
# ------------------------------------------------------------------


def _build_json_payload(
    *,
    delta: DeltaResult,
    report_id: str,
    generated_at: str,
    summary: ReportSummary,
    confidence: ConfidenceSummary,
    by_page: dict[int, list[Delta]],
    include_bbox: bool,
) -> dict[str, Any]:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_id": report_id,
        "generated_at": generated_at,
        "base_pid": delta.base_pid,
        "revised_pid": delta.revised_pid,
        "engine_version": delta.engine_version,
        "summary": summary.model_dump(),
        "counts": _counts_dict(delta.counts),
        "confidence": confidence.model_dump(),
        "pages": [
            {
                "page": page,
                "count": len(items),
                "changes": [_delta_to_json(d, include_bbox=include_bbox) for d in items],
            }
            for page, items in by_page.items()
        ],
        "deltas": [_delta_to_json(d, include_bbox=include_bbox) for d in delta.deltas],
        "alignment_stats": dict(delta.alignment_stats or {}),
        "by_type": _count_by_type(delta.deltas),
        "by_kind": {
            "added": delta.counts.added,
            "removed": delta.counts.removed,
            "modified": delta.counts.modified,
            "moved": delta.counts.moved,
        },
    }


def _counts_dict(counts: DeltaSummaryCounts) -> dict[str, int]:
    return {
        "added": counts.added,
        "removed": counts.removed,
        "modified": counts.modified,
        "moved": counts.moved,
        "total": counts.total,
    }


def _count_by_type(deltas: list[Delta]) -> dict[str, int]:
    out: dict[str, int] = {t.value: 0 for t in DeltaType}
    for d in deltas:
        out[d.type.value] = out.get(d.type.value, 0) + 1
    return out


def _delta_to_json(delta: Delta, *, include_bbox: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": delta.id,
        "type": delta.type.value,
        "kind": delta.kind.value,
        "page": delta.page,
        "old_value": delta.old_value,
        "new_value": delta.new_value,
        "confidence": delta.confidence,
        "description": delta.description,
        "base_element_id": delta.base_element_id,
        "revised_element_id": delta.revised_element_id,
    }
    if include_bbox:
        payload["bbox"] = _bbox_to_json(delta.bbox)
    return payload


def _bbox_to_json(bbox: BBox | None) -> dict[str, float | str] | None:
    if bbox is None:
        return None
    return {
        "x0": bbox.x0,
        "y0": bbox.y0,
        "x1": bbox.x1,
        "y1": bbox.y1,
        "unit": bbox.unit.value if hasattr(bbox.unit, "value") else str(bbox.unit),
    }


# ------------------------------------------------------------------
# Markdown
# ------------------------------------------------------------------


def _build_markdown(
    *,
    title: str,
    delta: DeltaResult,
    report_id: str,
    generated_at: str,
    summary: ReportSummary,
    confidence: ConfidenceSummary,
    by_page: dict[int, list[Delta]],
    include_bbox: bool,
) -> str:
    lines: list[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"| | |")
    lines.append(f"|---|---|")
    lines.append(f"| **Report ID** | `{report_id}` |")
    lines.append(f"| **Base PID** | `{delta.base_pid}` |")
    lines.append(f"| **Revised PID** | `{delta.revised_pid}` |")
    lines.append(f"| **Generated** | {generated_at} |")
    lines.append(f"| **Engine** | `{delta.engine_version}` |")
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append(summary.headline)
    lines.append("")
    if summary.total_changes:
        lines.append(
            f"- High-confidence changes (≥0.85): **{summary.high_confidence}**"
        )
        lines.append(
            f"- Low-confidence changes (<0.60): **{summary.low_confidence}**"
        )
        lines.append("")

    lines.append("## Counts")
    lines.append("")
    lines.append("| Kind | Count |")
    lines.append("|---|---:|")
    lines.append(f"| Added | {delta.counts.added} |")
    lines.append(f"| Removed | {delta.counts.removed} |")
    lines.append(f"| Modified | {delta.counts.modified} |")
    lines.append(f"| Moved | {delta.counts.moved} |")
    lines.append(f"| **Total** | **{delta.counts.total}** |")
    lines.append("")

    by_type = _count_by_type(delta.deltas)
    if summary.total_changes:
        lines.append("| Content type | Count |")
        lines.append("|---|---:|")
        for type_name, count in by_type.items():
            if count:
                lines.append(f"| {type_name} | {count} |")
        lines.append("")

    lines.append("## Confidence")
    lines.append("")
    if confidence.count == 0:
        lines.append("_No scored changes._")
        lines.append("")
    else:
        lines.append(f"- Mean: **{confidence.mean:.3f}**")
        lines.append(f"- Min / Max: **{confidence.min:.3f}** / **{confidence.max:.3f}**")
        lines.append("")
        lines.append("| Band | Count |")
        lines.append("|---|---:|")
        for label, count in confidence.by_band.items():
            lines.append(f"| {label} | {count} |")
        lines.append("")
        if confidence.by_kind:
            lines.append("| Kind | Mean confidence |")
            lines.append("|---|---:|")
            for kind, mean in confidence.by_kind.items():
                lines.append(f"| {kind} | {mean:.3f} |")
            lines.append("")

    lines.append("## Changes by page")
    lines.append("")
    if not by_page:
        lines.append("_No changes to list._")
        lines.append("")
    else:
        for page, items in by_page.items():
            lines.append(f"### Page {page}")
            lines.append("")
            lines.append(f"_{len(items)} change{'s' if len(items) != 1 else ''}_")
            lines.append("")
            for d in items:
                lines.extend(_format_change_markdown(d, include_bbox=include_bbox))
                lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(
        f"_Machine-readable JSON companion available via report "
        f"`{report_id}` (`schema_version={REPORT_SCHEMA_VERSION}`)._"
    )
    lines.append("")
    return "\n".join(lines)


def _format_change_markdown(delta: Delta, *, include_bbox: bool) -> list[str]:
    kind_badge = delta.kind.value.upper()
    type_badge = delta.type.value
    lines = [
        f"#### `{delta.id}` — {kind_badge} · {type_badge}",
        "",
        f"- **Confidence:** {delta.confidence:.3f}",
        f"- **Description:** {delta.description}",
    ]
    if delta.old_value is not None:
        lines.append(f"- **Old:** {_md_escape_inline(delta.old_value)}")
    if delta.new_value is not None:
        lines.append(f"- **New:** {_md_escape_inline(delta.new_value)}")
    if include_bbox and delta.bbox is not None:
        b = delta.bbox
        lines.append(
            f"- **BBox:** `({b.x0:.1f}, {b.y0:.1f}) → ({b.x1:.1f}, {b.y1:.1f})`"
        )
    if delta.base_element_id or delta.revised_element_id:
        lines.append(
            f"- **Elements:** `{delta.base_element_id or '—'}` → "
            f"`{delta.revised_element_id or '—'}`"
        )
    return lines


def _md_escape_inline(text: str) -> str:
    compact = " ".join(text.split())
    if len(compact) > 160:
        compact = compact[:157] + "..."
    # Prefer fenced inline feel without breaking tables.
    escaped = compact.replace("|", "\\|").replace("`", "'")
    return f"`{escaped}`"
