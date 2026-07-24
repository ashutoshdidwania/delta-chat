"""Compare pipeline — ingest → align → delta → report → index."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable

from delta_chat.adapters.ingest.registry import AdapterRegistry
from delta_chat.domain.document import CanonicalDocument, DocumentBytes
from delta_chat.ports.ingest import DocumentStore
from delta_chat.ports.observability import Tracer
from delta_chat.services.chat.index import RetrievalIndex
from delta_chat.services.delta.aligner import AlignmentEngine
from delta_chat.services.delta.engine import DeltaEngine
from delta_chat.services.delta.report import DeltaReportGenerator
from delta_chat.services.pipeline.sessions import ComparisonSession, ComparisonStore
from delta_chat.observability.null import NullTracer
from delta_chat.util.safety import UnsafeIdentifierError, validate_pid

logger = logging.getLogger(__name__)


class ComparePipeline:
    """Orchestrates a full document-pair comparison for the API layer."""

    def __init__(
        self,
        *,
        store: DocumentStore,
        registry: AdapterRegistry,
        aligner: AlignmentEngine,
        delta_engine: DeltaEngine,
        report_generator: DeltaReportGenerator,
        sessions: ComparisonStore,
        index_factory: Callable[[], RetrievalIndex],
        tracer: Tracer | None = None,
        max_upload_bytes: int = 50 * 1024 * 1024,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._store = store
        self._registry = registry
        self._aligner = aligner
        self._delta_engine = delta_engine
        self._reports = report_generator
        self._sessions = sessions
        self._index_factory = index_factory
        self._tracer = tracer or NullTracer()
        self._max_upload_bytes = max_upload_bytes
        self._log = logger_ or logger

    def ingest(self, pid: str) -> CanonicalDocument:
        with self._tracer.start_span("ingest", attributes={"pid": pid}) as span:
            document = self._store.resolve(pid)
            canonical = self._registry.to_canonical(document)
            span.set_attribute("source_format", canonical.source_format.value)
            span.set_attribute("pages", canonical.page_count())
            span.set_attribute("text_blocks", canonical.text_block_count())
            return canonical

    def compare(self, base_pid: str, revised_pid: str) -> ComparisonSession:
        with self._tracer.start_span(
            "pipeline.compare",
            attributes={"base_pid": base_pid, "revised_pid": revised_pid},
        ) as root:
            self._log.info(
                "compare.start",
                extra={"base_pid": base_pid, "revised_pid": revised_pid},
            )
            with self._tracer.start_span("ingest.base", attributes={"pid": base_pid}):
                doc_a = self.ingest(base_pid)
            with self._tracer.start_span("ingest.revised", attributes={"pid": revised_pid}):
                doc_b = self.ingest(revised_pid)

            with self._tracer.start_span("delta.align") as span:
                alignment = self._aligner.align(doc_a, doc_b)
                span.set_attribute("alignments", len(alignment.alignments))

            with self._tracer.start_span("delta.compute") as span:
                delta = self._delta_engine.compute(alignment, base=doc_a, revised=doc_b)
                span.set_attribute("delta.total", delta.counts.total)
                span.set_attribute("delta.added", delta.counts.added)
                span.set_attribute("delta.removed", delta.counts.removed)
                span.set_attribute("delta.modified", delta.counts.modified)
                span.set_attribute("delta.moved", delta.counts.moved)

            with self._tracer.start_span("report.render") as span:
                report = self._reports.generate(delta)
                span.set_attribute("report_id", report.report_id)

            with self._tracer.start_span("retrieval.index") as span:
                index: RetrievalIndex = self._index_factory()
                counts = index.index_pair(doc_a, doc_b, report)
                span.set_attribute("index.pid_a", counts.get("pid_a", 0))
                span.set_attribute("index.pid_b", counts.get("pid_b", 0))
                span.set_attribute("index.delta_report", counts.get("delta_report", 0))

            session = ComparisonSession(
                comparison_id=f"cmp-{uuid.uuid4().hex[:12]}",
                base_pid=base_pid,
                revised_pid=revised_pid,
                report_id=report.report_id or f"rpt-{uuid.uuid4().hex[:12]}",
                base_doc=doc_a,
                revised_doc=doc_b,
                delta=delta,
                report=report,
                index=index,
            )
            if report.report_id:
                session.report_id = report.report_id
            self._sessions.put(session)
            root.set_attribute("comparison_id", session.comparison_id)
            root.set_attribute("report_id", session.report_id)
            root.set_attribute("delta.total", delta.counts.total)
            self._log.info(
                "compare.done",
                extra={
                    "comparison_id": session.comparison_id,
                    "report_id": session.report_id,
                    "deltas": delta.counts.total,
                },
            )
            return session

    def upload(
        self,
        content: bytes,
        *,
        filename: str | None = None,
        revision_label: str | None = None,
        pid: str | None = None,
    ) -> DocumentBytes:
        if len(content) > self._max_upload_bytes:
            raise ValueError(
                f"Upload exceeds max_upload_bytes={self._max_upload_bytes} "
                f"(got {len(content)} bytes)"
            )
        with self._tracer.start_span(
            "upload",
            attributes={"filename": filename, "bytes": len(content)},
        ) as span:
            doc_pid = pid or f"pid-{uuid.uuid4().hex[:12]}"
            try:
                validate_pid(doc_pid)
            except UnsafeIdentifierError as exc:
                raise ValueError(str(exc)) from exc
            stored = self._store.put(
                doc_pid,
                content,
                filename=filename,
                content_type=_guess_content_type(filename),
                revision_label=revision_label,
            )
            span.set_attribute("pid", stored.pid)
            return stored


def _guess_content_type(filename: str | None) -> str | None:
    if not filename:
        return None
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return "application/pdf"
    if lower.endswith(".dwg"):
        return "application/acad"
    if lower.endswith(".dxf"):
        return "image/vnd.dxf"
    return "application/octet-stream"
