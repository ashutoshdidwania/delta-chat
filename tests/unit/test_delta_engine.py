"""Unit tests for DeltaEngine — alignment → typed Delta objects."""

from __future__ import annotations

from delta_chat.domain.delta import Alignment, AlignmentResult, Delta
from delta_chat.domain.document import (
    CanonicalDocument,
    Page,
    RevisionInfo,
    TextBlock,
    TextRole,
)
from delta_chat.domain.enums import (
    AlignmentStatus,
    ChangeKind,
    DeltaType,
    MatchKind,
    SourceFormat,
)
from delta_chat.domain.geometry import BBox, CoordinateUnit, Geometry, GeometryKind
from delta_chat.services.delta import AlignmentEngine, DeltaEngine
from delta_chat.services.delta.classifier import RuleBasedChangeClassifier


def _bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1, unit=CoordinateUnit.POINT, confidence=1.0)


def _doc(
    pid: str,
    blocks: list[tuple[str, str, BBox | None, TextRole]],
    *,
    geometries: list[Geometry] | None = None,
) -> CanonicalDocument:
    text_blocks = [
        TextBlock(block_id=bid, text=text, bbox=bbox, role=role, reading_order=i)
        for i, (bid, text, bbox, role) in enumerate(blocks)
    ]
    return CanonicalDocument(
        revision=RevisionInfo(pid=pid),
        source_format=SourceFormat.NATIVE_PDF,
        pages=[
            Page(
                page_number=1,
                width=612,
                height=792,
                text_blocks=text_blocks,
                geometries=geometries or [],
            )
        ],
    )


def _alignment(**kwargs: object) -> Alignment:
    defaults: dict[str, object] = {
        "status": AlignmentStatus.MATCHED,
        "match_kind": MatchKind.MODIFIED,
        "confidence": 0.8,
        "text_similarity": 0.8,
        "spatial_similarity": 0.9,
        "score": 0.82,
        "base_page": 1,
        "revised_page": 1,
    }
    defaults.update(kwargs)
    return Alignment(**defaults)  # type: ignore[arg-type]


def test_delta_has_required_fields() -> None:
    alignment = AlignmentResult(
        base_pid="a",
        revised_pid="b",
        alignments=[
            _alignment(
                match_kind=MatchKind.MODIFIED,
                base_element_id="t1",
                revised_element_id="r1",
                base_text="clearance 12 mm",
                revised_text="clearance 15 mm",
                base_bbox=_bbox(10, 10, 100, 30),
                revised_bbox=_bbox(10, 10, 100, 30),
            )
        ],
    )
    result = DeltaEngine().compute(alignment)
    assert len(result.deltas) == 1
    delta = result.deltas[0]
    assert isinstance(delta, Delta)
    assert delta.id.startswith("delta-")
    assert delta.type is DeltaType.DIMENSION
    assert delta.kind is ChangeKind.MODIFIED
    assert delta.page == 1
    assert delta.bbox is not None
    assert delta.old_value == "clearance 12 mm"
    assert delta.new_value == "clearance 15 mm"
    assert 0.0 < delta.confidence <= 1.0
    assert "Modified" in delta.description
    assert result.changes is result.deltas  # alias


def test_skips_identical_alignments() -> None:
    alignment = AlignmentResult(
        base_pid="a",
        revised_pid="b",
        alignments=[
            _alignment(
                match_kind=MatchKind.IDENTICAL,
                base_text="same",
                revised_text="same",
                confidence=1.0,
                text_similarity=1.0,
            ),
            _alignment(
                match_kind=MatchKind.ADDED,
                status=AlignmentStatus.REVISED_ONLY,
                revised_element_id="r2",
                revised_text="new note",
                revised_page=1,
                revised_bbox=_bbox(1, 1, 20, 20),
                confidence=0.9,
            ),
        ],
    )
    result = DeltaEngine().compute(alignment)
    assert len(result.deltas) == 1
    assert result.deltas[0].kind is ChangeKind.ADDED
    assert result.counts.added == 1
    assert result.counts.total == 1


def test_added_removed_moved_modified_kinds() -> None:
    alignment = AlignmentResult(
        base_pid="a",
        revised_pid="b",
        alignments=[
            _alignment(
                match_kind=MatchKind.DELETED,
                status=AlignmentStatus.BASE_ONLY,
                base_element_id="t1",
                base_text="gone",
                base_bbox=_bbox(0, 0, 10, 10),
            ),
            _alignment(
                match_kind=MatchKind.ADDED,
                status=AlignmentStatus.REVISED_ONLY,
                revised_element_id="r1",
                revised_text="fresh",
                revised_bbox=_bbox(0, 20, 10, 30),
            ),
            _alignment(
                match_kind=MatchKind.MOVED,
                base_element_id="t2",
                revised_element_id="r2",
                base_text="label",
                revised_text="label",
                base_page=1,
                revised_page=1,
                base_bbox=_bbox(0, 0, 40, 10),
                revised_bbox=_bbox(400, 400, 440, 410),
                text_similarity=1.0,
                spatial_similarity=0.05,
            ),
            _alignment(
                match_kind=MatchKind.MODIFIED,
                base_element_id="t3",
                revised_element_id="r3",
                base_text="open",
                revised_text="closed",
                base_bbox=_bbox(50, 50, 80, 60),
                revised_bbox=_bbox(50, 50, 80, 60),
            ),
        ],
    )
    result = DeltaEngine().compute(alignment)
    kinds = {d.kind for d in result.deltas}
    assert kinds == {
        ChangeKind.REMOVED,
        ChangeKind.ADDED,
        ChangeKind.MOVED,
        ChangeKind.MODIFIED,
    }
    assert result.counts.total == 4


def test_type_resolution_note_table_geometry_from_docs() -> None:
    base = _doc(
        "a",
        [
            ("n1", "NOTE: wear PPE", _bbox(0, 0, 50, 10), TextRole.NOTE),
            ("tb1", "A | B | C", _bbox(0, 20, 50, 30), TextRole.TABLE_CELL),
        ],
        geometries=[
            Geometry(
                geometry_id="g1",
                kind=GeometryKind.LINE,
                bbox=_bbox(0, 40, 20, 41),
            )
        ],
    )
    revised = _doc(
        "b",
        [
            ("n1", "NOTE: wear PPE and gloves", _bbox(0, 0, 50, 10), TextRole.NOTE),
            ("tb1", "A | B | D", _bbox(0, 20, 50, 30), TextRole.TABLE_CELL),
        ],
        geometries=[
            Geometry(
                geometry_id="g1",
                kind=GeometryKind.LINE,
                bbox=_bbox(0, 40, 25, 41),
            )
        ],
    )
    alignment = AlignmentResult(
        base_pid="a",
        revised_pid="b",
        alignments=[
            _alignment(
                match_kind=MatchKind.MODIFIED,
                base_element_id="n1",
                revised_element_id="n1",
                base_text="NOTE: wear PPE",
                revised_text="NOTE: wear PPE and gloves",
            ),
            _alignment(
                match_kind=MatchKind.MODIFIED,
                base_element_id="tb1",
                revised_element_id="tb1",
                base_text="A | B | C",
                revised_text="A | B | D",
            ),
            _alignment(
                match_kind=MatchKind.MODIFIED,
                base_element_id="g1",
                revised_element_id="g1",
                base_text=None,
                revised_text=None,
                base_bbox=_bbox(0, 40, 20, 41),
                revised_bbox=_bbox(0, 40, 25, 41),
            ),
        ],
    )
    result = DeltaEngine().compute(alignment, base=base, revised=revised)
    types = {d.type for d in result.deltas}
    assert DeltaType.NOTE in types
    assert DeltaType.TABLE in types
    assert DeltaType.GEOMETRY in types


def test_moved_and_modified_description() -> None:
    alignment = AlignmentResult(
        base_pid="a",
        revised_pid="b",
        alignments=[
            _alignment(
                match_kind=MatchKind.MOVED_AND_MODIFIED,
                base_element_id="t1",
                revised_element_id="r1",
                base_text="Valve open",
                revised_text="Valve closed",
                base_page=1,
                revised_page=2,
                text_similarity=0.7,
                spatial_similarity=0.1,
            )
        ],
    )
    result = DeltaEngine().compute(alignment)
    delta = result.deltas[0]
    assert delta.kind is ChangeKind.MODIFIED
    assert delta.attributes.get("also_moved") is True
    assert "Moved and modified" in delta.description
    assert delta.page == 2


def test_end_to_end_align_then_delta() -> None:
    base = _doc(
        "a",
        [
            ("t1", "Pump P-101", _bbox(10, 10, 80, 30), TextRole.PLAIN),
            ("t2", "Delete this", _bbox(10, 40, 80, 60), TextRole.PLAIN),
            ("t3", "NOTE: check oil", _bbox(10, 70, 120, 90), TextRole.NOTE),
        ],
    )
    revised = _doc(
        "b",
        [
            ("r1", "Pump P-101", _bbox(10, 10, 80, 30), TextRole.PLAIN),
            ("r2", "NOTE: check oil level", _bbox(10, 70, 140, 90), TextRole.NOTE),
            ("r3", "Brand new tag", _bbox(10, 100, 100, 120), TextRole.PLAIN),
        ],
    )
    result = DeltaEngine().compute_from_documents(base, revised)
    assert result.base_pid == "a"
    assert result.revised_pid == "b"
    assert result.counts.total >= 2
    assert all(d.id and d.description and d.type for d in result.deltas)
    assert all(0.0 <= d.confidence <= 1.0 for d in result.deltas)


def test_classifier_port_directly() -> None:
    clf = RuleBasedChangeClassifier()
    deltas = clf.classify(
        [
            _alignment(
                match_kind=MatchKind.ADDED,
                status=AlignmentStatus.REVISED_ONLY,
                revised_text="hello",
                revised_page=3,
                revised_bbox=_bbox(1, 1, 2, 2),
            )
        ]
    )
    assert deltas[0].type is DeltaType.TEXT
    assert deltas[0].page == 3
    assert deltas[0].old_value is None
    assert deltas[0].new_value == "hello"
