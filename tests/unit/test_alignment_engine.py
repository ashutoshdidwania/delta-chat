"""Unit tests for RapidFuzz alignment engine."""

from __future__ import annotations

from delta_chat.domain.document import (
    CanonicalDocument,
    Page,
    RevisionInfo,
    TextBlock,
)
from delta_chat.domain.enums import AlignmentStatus, MatchKind, SourceFormat
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.services.delta.aligner import AlignmentEngine, RapidFuzzContentAligner


def _bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1, unit=CoordinateUnit.POINT, confidence=1.0)


def _doc(pid: str, blocks: list[tuple[str, str, BBox | None]], *, page: int = 1) -> CanonicalDocument:
    text_blocks = [
        TextBlock(block_id=bid, text=text, bbox=bbox, reading_order=i)
        for i, (bid, text, bbox) in enumerate(blocks)
    ]
    return CanonicalDocument(
        revision=RevisionInfo(pid=pid, revision_label=pid),
        source_format=SourceFormat.NATIVE_PDF,
        pages=[
            Page(
                page_number=page,
                width=612,
                height=792,
                text_blocks=text_blocks,
            )
        ],
    )


def test_identical_blocks_match_with_high_confidence() -> None:
    box = _bbox(10, 10, 100, 30)
    base = _doc("a", [("t1", "Pump P-101", box)])
    revised = _doc("b", [("t1", "Pump P-101", box)])
    result = AlignmentEngine().align(base, revised)
    assert len(result.matched) == 1
    m = result.matched[0]
    assert m.match_kind is MatchKind.IDENTICAL
    assert m.confidence >= 0.7
    assert m.text_similarity == 1.0
    assert m.status is AlignmentStatus.MATCHED


def test_detects_modified_text_not_raw_diff() -> None:
    box = _bbox(10, 10, 120, 30)
    base = _doc("a", [("t1", "Check valve clearance 12 mm", box)])
    revised = _doc("b", [("t9", "Check valve clearance 15 mm", box)])
    result = AlignmentEngine().align(base, revised)
    assert len(result.by_kind(MatchKind.MODIFIED)) == 1
    mod = result.by_kind(MatchKind.MODIFIED)[0]
    assert mod.base_element_id == "t1"
    assert mod.revised_element_id == "t9"
    assert 0.55 <= mod.text_similarity < 0.97
    assert mod.confidence > 0.0
    # Similarity scorer — not equality
    assert mod.base_text != mod.revised_text


def test_detects_moved_text() -> None:
    base = _doc("a", [("t1", "NOTE: Isolate pump before service", _bbox(10, 10, 200, 30))])
    revised = _doc(
        "b",
        [("t1", "NOTE: Isolate pump before service", _bbox(300, 500, 490, 520))],
    )
    result = AlignmentEngine().align(base, revised)
    moved = result.by_kind(MatchKind.MOVED)
    assert len(moved) == 1
    assert moved[0].text_similarity >= 0.97
    assert moved[0].spatial_similarity < 0.45


def test_detects_deleted_and_added() -> None:
    base = _doc(
        "a",
        [
            ("t1", "Keep this line", _bbox(10, 10, 100, 30)),
            ("t2", "Delete me entirely", _bbox(10, 40, 100, 60)),
        ],
    )
    revised = _doc(
        "b",
        [
            ("r1", "Keep this line", _bbox(10, 10, 100, 30)),
            ("r2", "Brand new annotation", _bbox(10, 80, 140, 100)),
        ],
    )
    result = AlignmentEngine().align(base, revised)
    deleted = result.by_kind(MatchKind.DELETED)
    added = result.by_kind(MatchKind.ADDED)
    assert len(deleted) == 1
    assert deleted[0].base_text == "Delete me entirely"
    assert deleted[0].status is AlignmentStatus.BASE_ONLY
    assert deleted[0].confidence > 0.0
    assert len(added) == 1
    assert added[0].revised_text == "Brand new annotation"
    assert added[0].status is AlignmentStatus.REVISED_ONLY


def test_moved_and_modified() -> None:
    base = _doc("a", [("t1", "Valve V-101 normally open", _bbox(10, 10, 150, 30))])
    revised = _doc(
        "b",
        [("r1", "Valve V-101 normally closed", _bbox(400, 600, 540, 620))],
    )
    result = AlignmentEngine().align(base, revised)
    kinds = {a.match_kind for a in result.matched}
    assert MatchKind.MOVED_AND_MODIFIED in kinds or MatchKind.MODIFIED in kinds
    matched = result.matched[0]
    assert matched.base_element_id == "t1"
    assert matched.revised_element_id == "r1"
    assert matched.confidence > 0.0


def test_fuzzy_reorder_still_aligns() -> None:
    """token_set style scoring should align despite word order changes."""
    box = _bbox(10, 10, 200, 40)
    base = _doc("a", [("t1", "discharge pressure transmitter PT-201", box)])
    revised = _doc("b", [("r1", "PT-201 discharge pressure transmitter", box)])
    aligner = RapidFuzzContentAligner()
    result = aligner.align_documents(base, revised)
    assert len(result.matched) == 1
    assert result.matched[0].text_similarity >= 0.85


def test_does_not_force_weak_matches() -> None:
    base = _doc("a", [("t1", "Alpha Bravo Charlie", _bbox(10, 10, 100, 30))])
    revised = _doc("b", [("r1", "Xylophone Zebra 999", _bbox(10, 10, 100, 30))])
    result = AlignmentEngine().align(base, revised)
    assert result.matched == []
    assert len(result.by_kind(MatchKind.DELETED)) == 1
    assert len(result.by_kind(MatchKind.ADDED)) == 1


def test_content_aligner_port_contract() -> None:
    box = _bbox(1, 1, 50, 20)
    base = _doc("a", [("t1", "Same", box)])
    revised = _doc("b", [("r1", "Same", box)])
    aligner = RapidFuzzContentAligner()
    alignments = aligner.align(base, revised)
    assert isinstance(alignments, list)
    assert alignments[0].confidence >= 0.0
    assert alignments[0].evidence.get("scorer") == "rapidfuzz"


def test_stats_populated() -> None:
    base = _doc("a", [("t1", "A", _bbox(0, 0, 10, 10)), ("t2", "Gone", _bbox(0, 20, 10, 30))])
    revised = _doc("b", [("r1", "A", _bbox(0, 0, 10, 10)), ("r2", "New", _bbox(0, 40, 10, 50))])
    result = AlignmentEngine().align(base, revised)
    assert result.stats["identical"] == 1
    assert result.stats["deleted"] == 1
    assert result.stats["added"] == 1
    assert "mean_confidence" in result.stats
