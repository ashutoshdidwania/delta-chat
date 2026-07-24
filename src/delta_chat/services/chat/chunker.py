"""Page-oriented chunking for documents and delta reports."""

from __future__ import annotations

import logging
import re
from typing import Any

from delta_chat.domain.chat import Chunk
from delta_chat.domain.document import CanonicalDocument, Page
from delta_chat.domain.enums import CitationSource
from delta_chat.domain.geometry import BBox
from delta_chat.domain.report import DeltaReport
from delta_chat.ports.retrieval import Chunker

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")


class PageChunker(Chunker):
    """
    Chunk by page.

    * Documents → one chunk per page (text blocks in reading order)
    * Delta reports → summary chunk + one chunk per page group of changes
    """

    def __init__(
        self,
        *,
        max_chars: int = 4000,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._max_chars = max_chars
        self._log = logger_ or logger

    def chunk_document(
        self,
        document: CanonicalDocument,
        *,
        source: CitationSource,
    ) -> list[Chunk]:
        if source is CitationSource.DELTA_REPORT:
            raise ValueError("Use chunk_report() for delta reports")

        chunks: list[Chunk] = []
        for page in document.pages:
            text, bbox = _page_text_and_bbox(page)
            if not text.strip():
                continue
            for part_idx, part in enumerate(_split_long(text, self._max_chars)):
                chunk_id = f"{source.value}:{document.pid}:p{page.page_number}"
                if part_idx:
                    chunk_id = f"{chunk_id}#part{part_idx}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        source=source,
                        pid=document.pid,
                        page=page.page_number,
                        bbox=bbox,
                        text=part,
                        metadata={
                            "revision_label": document.revision_label,
                            "source_format": document.source_format.value,
                            "sheet_label": page.metadata.sheet_label,
                            "part": part_idx,
                        },
                    )
                )
        self._log.info(
            "chunk.document",
            extra={"pid": document.pid, "source": source.value, "chunks": len(chunks)},
        )
        return chunks

    def chunk_report(self, report: DeltaReport) -> list[Chunk]:
        chunks: list[Chunk] = []
        payload = report.json_payload or {}
        summary = payload.get("summary") or {}
        counts = payload.get("counts") or {}

        summary_bits = [
            f"Delta report {report.report_id or ''}".strip(),
            f"Base PID: {report.base_pid}",
            f"Revised PID: {report.revised_pid}",
        ]
        if summary.get("headline"):
            summary_bits.append(str(summary["headline"]))
        if counts:
            summary_bits.append(
                "Counts — "
                f"added={counts.get('added', 0)}, "
                f"removed={counts.get('removed', 0)}, "
                f"modified={counts.get('modified', 0)}, "
                f"moved={counts.get('moved', 0)}, "
                f"total={counts.get('total', 0)}"
            )
        conf = payload.get("confidence") or {}
        if conf.get("mean") is not None:
            summary_bits.append(
                f"Confidence mean={conf.get('mean')} "
                f"min={conf.get('min')} max={conf.get('max')}"
            )

        chunks.append(
            Chunk(
                chunk_id=f"delta_report:{report.report_id or 'anon'}:summary",
                source=CitationSource.DELTA_REPORT,
                pid=None,
                page=None,
                change_id=None,
                text="\n".join(summary_bits),
                metadata={
                    "section": "summary",
                    "base_pid": report.base_pid,
                    "revised_pid": report.revised_pid,
                    "report_id": report.report_id,
                },
            )
        )

        pages = payload.get("pages") or _pages_from_result(report)
        for page_entry in pages:
            page_no = int(page_entry.get("page") or 1)
            changes = page_entry.get("changes") or []
            lines = [f"Delta changes on page {page_no} ({len(changes)} items):"]
            change_ids: list[str] = []
            for change in changes:
                change_ids.append(str(change.get("id") or ""))
                lines.append(_format_change_line(change))
            text = "\n".join(lines)
            if not changes:
                continue
            for part_idx, part in enumerate(_split_long(text, self._max_chars)):
                chunk_id = f"delta_report:{report.report_id or 'anon'}:p{page_no}"
                if part_idx:
                    chunk_id = f"{chunk_id}#part{part_idx}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        source=CitationSource.DELTA_REPORT,
                        pid=report.revised_pid,
                        page=page_no,
                        change_id=change_ids[0] if change_ids else None,
                        text=part,
                        metadata={
                            "section": "page_changes",
                            "base_pid": report.base_pid,
                            "revised_pid": report.revised_pid,
                            "report_id": report.report_id,
                            "change_ids": [c for c in change_ids if c],
                            "change_count": len(changes),
                            "part": part_idx,
                        },
                    )
                )

        self._log.info(
            "chunk.report",
            extra={
                "report_id": report.report_id,
                "chunks": len(chunks),
                "base_pid": report.base_pid,
                "revised_pid": report.revised_pid,
            },
        )
        return chunks


def citations_from_retrieved(
    retrieved: list[Any],
    *,
    excerpt_chars: int = 400,
) -> list[Any]:
    """Build Citation objects from RetrievedChunk list (no LLM)."""
    from delta_chat.domain.chat import Citation, RetrievedChunk

    citations = []
    for item in retrieved:
        if not isinstance(item, RetrievedChunk):
            continue
        chunk = item.chunk
        excerpt = _WS_RE.sub(" ", chunk.text).strip()
        if len(excerpt) > excerpt_chars:
            excerpt = excerpt[: excerpt_chars - 1] + "…"
        # FAISS IP on L2-normalized vectors ≈ cosine in [-1, 1]; clamp to [0, 1]
        confidence = max(0.0, min(1.0, float(item.score)))
        citations.append(
            Citation(
                source=chunk.source,
                pid=chunk.pid,
                page=chunk.page,
                bbox=chunk.bbox,
                change_id=chunk.change_id,
                excerpt=excerpt,
                confidence=confidence,
            )
        )
    return citations


def _page_text_and_bbox(page: Page) -> tuple[str, BBox | None]:
    blocks = sorted(
        page.text_blocks,
        key=lambda b: (b.reading_order is None, b.reading_order or 0, b.bbox.y0 if b.bbox else 0),
    )
    parts = [b.text.strip() for b in blocks if b.text and b.text.strip()]
    text = "\n".join(parts)
    bboxes = [b.bbox for b in blocks if b.bbox is not None]
    if not bboxes:
        return text, None
    return text, BBox(
        x0=min(b.x0 for b in bboxes),
        y0=min(b.y0 for b in bboxes),
        x1=max(b.x1 for b in bboxes),
        y1=max(b.y1 for b in bboxes),
        unit=bboxes[0].unit,
    )


def _split_long(text: str, max_chars: int) -> list[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            split_at = text.rfind("\n", start, end)
            if split_at <= start:
                split_at = end
            end = split_at
        if end <= start:
            end = min(start + max_chars, len(text))
        parts.append(text[start:end].strip())
        start = end
    return [p for p in parts if p]


def _format_change_line(change: dict[str, Any]) -> str:
    cid = change.get("id", "?")
    kind = change.get("kind", "?")
    ctype = change.get("type", "?")
    conf = change.get("confidence", "")
    desc = change.get("description") or ""
    old = change.get("old_value")
    new = change.get("new_value")
    bits = [f"- [{cid}] {kind}/{ctype} conf={conf}: {desc}"]
    if old is not None:
        bits.append(f"  old: {old}")
    if new is not None:
        bits.append(f"  new: {new}")
    return "\n".join(bits)


def _pages_from_result(report: DeltaReport) -> list[dict[str, Any]]:
    """Fallback when json_payload lacks pages — group result.deltas."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    for d in report.result.deltas:
        grouped.setdefault(d.page, []).append(
            {
                "id": d.id,
                "type": d.type.value,
                "kind": d.kind.value,
                "page": d.page,
                "old_value": d.old_value,
                "new_value": d.new_value,
                "confidence": d.confidence,
                "description": d.description,
            }
        )
    return [
        {"page": page, "count": len(items), "changes": items}
        for page, items in sorted(grouped.items())
    ]
