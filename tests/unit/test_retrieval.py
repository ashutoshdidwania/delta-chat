"""Unit tests for page chunking, FAISS retrieval, and citations (LLM-free)."""

from __future__ import annotations

import importlib.util

import pytest

from delta_chat.adapters.embeddings import HashingEmbeddingProvider
from delta_chat.adapters.storage.faiss_store import FaissVectorStore
from delta_chat.domain.delta import Delta, DeltaResult, DeltaSummaryCounts
from delta_chat.domain.document import CanonicalDocument, Page, RevisionInfo, TextBlock
from delta_chat.domain.enums import ChangeKind, CitationSource, DeltaType, SourceFormat
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.domain.report import DeltaReport
from delta_chat.services.chat import PageChunker, RetrievalIndex
from delta_chat.services.chat.chunker import citations_from_retrieved
from delta_chat.services.delta import DeltaReportGenerator

faiss_available = importlib.util.find_spec("faiss") is not None


def _bbox(x0: float = 0, y0: float = 0, x1: float = 50, y1: float = 20) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1, unit=CoordinateUnit.POINT)


def _doc(pid: str, pages: list[tuple[int, list[str]]]) -> CanonicalDocument:
    page_models = []
    for page_no, lines in pages:
        blocks = [
            TextBlock(block_id=f"{pid}-p{page_no}-t{i}", text=line, bbox=_bbox(0, i * 20, 100, i * 20 + 15), reading_order=i)
            for i, line in enumerate(lines)
        ]
        page_models.append(
            Page(page_number=page_no, width=612, height=792, text_blocks=blocks)
        )
    return CanonicalDocument(
        revision=RevisionInfo(pid=pid),
        source_format=SourceFormat.NATIVE_PDF,
        pages=page_models,
    )


def _report(base_pid: str, revised_pid: str) -> DeltaReport:
    result = DeltaResult(
        base_pid=base_pid,
        revised_pid=revised_pid,
        deltas=[
            Delta(
                id="delta-0001",
                type=DeltaType.NOTE,
                kind=ChangeKind.MODIFIED,
                page=1,
                bbox=_bbox(),
                old_value="NOTE: check oil",
                new_value="NOTE: check oil level",
                confidence=0.9,
                description="Modified note on page 1",
            ),
            Delta(
                id="delta-0002",
                type=DeltaType.DIMENSION,
                kind=ChangeKind.ADDED,
                page=2,
                bbox=_bbox(),
                old_value=None,
                new_value="15 mm clearance",
                confidence=0.85,
                description="Added dimension on page 2",
            ),
        ],
        counts=DeltaSummaryCounts(added=1, modified=1),
    )
    return DeltaReportGenerator().generate(result)


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_page_chunker_chunks_by_page() -> None:
    doc = _doc("a", [(1, ["Pump P-101", "Discharge line"]), (2, ["Valve V-201"])])
    chunks = PageChunker().chunk_document(doc, source=CitationSource.PID_A)
    assert len(chunks) == 2
    assert chunks[0].page == 1
    assert "Pump P-101" in chunks[0].text
    assert chunks[0].source is CitationSource.PID_A
    assert chunks[1].page == 2


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_page_chunker_report_summary_and_pages() -> None:
    report = _report("a", "b")
    chunks = PageChunker().chunk_report(report)
    assert any(c.metadata.get("section") == "summary" for c in chunks)
    page_chunks = [c for c in chunks if c.metadata.get("section") == "page_changes"]
    assert {c.page for c in page_chunks} == {1, 2}
    assert all(c.source is CitationSource.DELTA_REPORT for c in chunks)


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_index_pair_and_retrieve_with_citations() -> None:
    doc_a = _doc("pid-a", [(1, ["Export gas compressor suction pressure PT-101"])])
    doc_b = _doc("pid-b", [(1, ["Export gas compressor suction pressure PT-101A"])])
    report = _report("pid-a", "pid-b")

    embedder = HashingEmbeddingProvider(dimensions=64)
    store = FaissVectorStore(dimensions=embedder.dimensions)
    index = RetrievalIndex(embedder=embedder, store=store)

    counts = index.index_pair(doc_a, doc_b, report)
    assert counts["pid_a"] >= 1
    assert counts["pid_b"] >= 1
    assert counts["delta_report"] >= 2

    # Exact text from doc A should retrieve PID_A with citation
    query = "Export gas compressor suction pressure PT-101"
    result = index.retrieve(query, k=5)
    assert result.chunks
    assert result.citations
    assert result.grounded is True
    top = result.chunks[0]
    assert top.chunk.source in {
        CitationSource.PID_A,
        CitationSource.PID_B,
        CitationSource.DELTA_REPORT,
    }
    cite = result.citations[0]
    assert cite.excerpt
    assert cite.source is top.chunk.source
    assert 0.0 <= cite.confidence <= 1.0


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_retrieve_can_filter_to_delta_report() -> None:
    doc_a = _doc("pid-a", [(1, ["alpha unique token aaa"])])
    doc_b = _doc("pid-b", [(1, ["beta unique token bbb"])])
    report = _report("pid-a", "pid-b")
    embedder = HashingEmbeddingProvider(dimensions=64)
    index = RetrievalIndex(
        embedder=embedder,
        store=FaissVectorStore(dimensions=embedder.dimensions),
    )
    index.index_pair(doc_a, doc_b, report)

    # Query text that appears in the report page chunk
    result = index.retrieve(
        "Modified note on page 1 check oil level",
        sources=[CitationSource.DELTA_REPORT],
        k=5,
    )
    assert result.chunks
    assert all(c.chunk.source is CitationSource.DELTA_REPORT for c in result.chunks)
    assert all(c.source is CitationSource.DELTA_REPORT for c in result.citations)


@pytest.mark.skipif(not faiss_available, reason="faiss not installed")
def test_faiss_store_search_ranks_identical_highest() -> None:
    embedder = HashingEmbeddingProvider(dimensions=32)
    store = FaissVectorStore(dimensions=32)
    from delta_chat.domain.chat import Chunk

    chunks = [
        Chunk(chunk_id="1", source=CitationSource.PID_A, pid="a", page=1, text="hello world"),
        Chunk(chunk_id="2", source=CitationSource.PID_B, pid="b", page=1, text="completely different"),
    ]
    vectors = embedder.embed([c.text for c in chunks])
    store.upsert(chunks, vectors)

    query_vec = embedder.embed(["hello world"])[0]
    hits = store.search(query_vec, k=2)
    assert hits[0].chunk.chunk_id == "1"
    assert hits[0].score >= hits[1].score


def test_citations_from_retrieved_no_llm() -> None:
    from delta_chat.domain.chat import Chunk, RetrievedChunk

    retrieved = [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="c1",
                source=CitationSource.PID_A,
                pid="a",
                page=3,
                text="Valve V-101 normally open",
                change_id=None,
            ),
            score=0.91,
            rank=1,
        )
    ]
    citations = citations_from_retrieved(retrieved)
    assert len(citations) == 1
    assert citations[0].page == 3
    assert citations[0].pid == "a"
    assert "Valve" in citations[0].excerpt
    assert citations[0].confidence == pytest.approx(0.91)


def test_retrieval_index_rejects_wrong_document_source() -> None:
    if not faiss_available:
        pytest.skip("faiss not installed")
    embedder = HashingEmbeddingProvider(dimensions=32)
    index = RetrievalIndex(
        embedder=embedder,
        store=FaissVectorStore(dimensions=32),
    )
    doc = _doc("a", [(1, ["x"])])
    with pytest.raises(ValueError):
        index.index_document(doc, source=CitationSource.DELTA_REPORT)


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None or not faiss_available,
    reason="sentence-transformers / faiss not installed",
)
def test_sentence_transformers_optional_smoke() -> None:
    """Optional smoke test — downloads model on first run if extras installed."""
    from delta_chat.adapters.embeddings import SentenceTransformerEmbeddingProvider

    embedder = SentenceTransformerEmbeddingProvider()
    vectors = embedder.embed(["pump discharge pressure"])
    assert len(vectors) == 1
    assert len(vectors[0]) == embedder.dimensions
    assert embedder.dimensions > 0
