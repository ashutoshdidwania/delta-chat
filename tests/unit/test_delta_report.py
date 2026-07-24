"""Unit tests for Delta Report Generator (Markdown + JSON)."""

from __future__ import annotations

import json

from delta_chat.domain.delta import Delta, DeltaResult, DeltaSummaryCounts
from delta_chat.domain.enums import ChangeKind, DeltaType
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.services.delta.report import DeltaReportGenerator, MarkdownJsonReportRenderer


def _bbox() -> BBox:
    return BBox(x0=10, y0=20, x1=110, y1=40, unit=CoordinateUnit.POINT)


def _sample_result() -> DeltaResult:
    deltas = [
        Delta(
            id="delta-0001",
            type=DeltaType.TEXT,
            kind=ChangeKind.ADDED,
            page=1,
            bbox=_bbox(),
            old_value=None,
            new_value="Brand new tag",
            confidence=0.92,
            description='Added text: “Brand new tag”',
            revised_element_id="r1",
        ),
        Delta(
            id="delta-0002",
            type=DeltaType.NOTE,
            kind=ChangeKind.MODIFIED,
            page=1,
            bbox=_bbox(),
            old_value="NOTE: check oil",
            new_value="NOTE: check oil level",
            confidence=0.81,
            description="Modified note: …",
            base_element_id="t3",
            revised_element_id="r2",
        ),
        Delta(
            id="delta-0003",
            type=DeltaType.DIMENSION,
            kind=ChangeKind.REMOVED,
            page=2,
            bbox=_bbox(),
            old_value="12 mm",
            new_value=None,
            confidence=0.55,
            description='Removed dimension: “12 mm”',
            base_element_id="t9",
        ),
        Delta(
            id="delta-0004",
            type=DeltaType.TEXT,
            kind=ChangeKind.MOVED,
            page=2,
            bbox=_bbox(),
            old_value="Label A",
            new_value="Label A",
            confidence=0.88,
            description="Moved text …",
            base_element_id="t2",
            revised_element_id="r8",
        ),
    ]
    return DeltaResult(
        base_pid="pid-a",
        revised_pid="pid-b",
        deltas=deltas,
        counts=DeltaSummaryCounts(added=1, removed=1, modified=1, moved=1),
        alignment_stats={"matched": 3},
        engine_version="0.1.0",
    )


def test_report_contains_markdown_and_json() -> None:
    report = DeltaReportGenerator().generate(_sample_result())
    assert report.report_id
    assert report.markdown.startswith("# Document Delta Report")
    assert isinstance(report.json_payload, dict)
    assert report.summary is not None
    assert report.confidence is not None
    # JSON must be serializable
    raw = json.dumps(report.json_payload)
    assert "pid-a" in raw


def test_markdown_has_summary_counts_confidence_pages() -> None:
    md = DeltaReportGenerator().generate_markdown(_sample_result())
    assert "## Summary" in md
    assert "## Counts" in md
    assert "## Confidence" in md
    assert "## Changes by page" in md
    assert "### Page 1" in md
    assert "### Page 2" in md
    assert "| Added | 1 |" in md
    assert "**Total**" in md
    assert "delta-0001" in md
    assert "Mean:" in md


def test_json_payload_structure() -> None:
    payload = DeltaReportGenerator().generate_json(_sample_result())
    assert payload["schema_version"] == "1.0.0"
    assert payload["base_pid"] == "pid-a"
    assert payload["revised_pid"] == "pid-b"
    assert payload["counts"]["total"] == 4
    assert payload["summary"]["total_changes"] == 4
    assert payload["summary"]["pages_touched"] == 2
    assert "mean" in payload["confidence"]
    assert "by_band" in payload["confidence"]
    assert len(payload["pages"]) == 2
    assert payload["pages"][0]["page"] == 1
    assert payload["pages"][0]["count"] == 2
    assert len(payload["deltas"]) == 4
    change = payload["deltas"][0]
    for key in ("id", "type", "kind", "page", "old_value", "new_value", "confidence", "description"):
        assert key in change
    assert change["bbox"]["x0"] == 10


def test_changes_grouped_by_page_in_json() -> None:
    payload = DeltaReportGenerator().generate_json(_sample_result())
    pages = {p["page"]: p for p in payload["pages"]}
    assert {c["id"] for c in pages[1]["changes"]} == {"delta-0001", "delta-0002"}
    assert {c["id"] for c in pages[2]["changes"]} == {"delta-0003", "delta-0004"}


def test_confidence_summary_bands() -> None:
    report = DeltaReportGenerator().generate(_sample_result())
    assert report.confidence is not None
    assert report.confidence.count == 4
    assert report.confidence.by_band["high (≥0.85)"] == 2  # 0.92, 0.88
    assert report.confidence.by_band["medium (0.60–0.85)"] == 1  # 0.81
    assert report.confidence.by_band["low (<0.60)"] == 1  # 0.55
    assert report.summary is not None
    assert report.summary.high_confidence == 2
    assert report.summary.low_confidence == 1


def test_empty_delta_result() -> None:
    empty = DeltaResult(base_pid="a", revised_pid="b")
    report = MarkdownJsonReportRenderer().render(empty)
    assert "No meaningful changes" in report.markdown
    assert report.json_payload["counts"]["total"] == 0
    assert report.json_payload["pages"] == []
    assert report.confidence is not None
    assert report.confidence.count == 0


def test_renderer_port_contract() -> None:
    renderer = MarkdownJsonReportRenderer(title="Custom Title")
    report = renderer.render(_sample_result())
    assert report.markdown.startswith("# Custom Title")
    assert report.result.counts.total == 4
