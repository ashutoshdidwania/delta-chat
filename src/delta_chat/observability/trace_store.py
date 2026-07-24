"""Per-request trace accumulator — flushed as JSON under ``traces/``."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SpanRecord:
    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_time_ns: int
    end_time_ns: int | None = None
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    exception: str | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.end_time_ns is None:
            return None
        return round((self.end_time_ns - self.start_time_ns) / 1_000_000, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "start_time_ns": self.start_time_ns,
            "end_time_ns": self.end_time_ns,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
            "exception": self.exception,
        }


@dataclass
class RequestTrace:
    correlation_id: str
    started_at: float = field(default_factory=time.time)
    method: str | None = None
    path: str | None = None
    status_code: int | None = None
    spans: list[SpanRecord] = field(default_factory=list)
    logs: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    llm_calls: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        ended = time.time()
        return {
            "correlation_id": self.correlation_id,
            "started_at": self.started_at,
            "ended_at": ended,
            "duration_ms": round((ended - self.started_at) * 1000, 3),
            "http": {
                "method": self.method,
                "path": self.path,
                "status_code": self.status_code,
            },
            "spans": [s.to_dict() for s in self.spans],
            "llm_calls": self.llm_calls,
            "metrics": self.metrics,
            "logs": self.logs,
            "summary": {
                "span_count": len(self.spans),
                "llm_calls": len(self.llm_calls),
                "total_tokens": sum(c.get("total_tokens", 0) or 0 for c in self.llm_calls),
                "estimated_cost_usd": round(
                    sum(c.get("estimated_cost_usd") or 0.0 for c in self.llm_calls), 8
                ),
                "stages": [s.name for s in self.spans],
            },
        }


class TraceStore:
    """Thread-safe store that writes one JSON file per correlation id."""

    def __init__(
        self,
        traces_dir: Path | str = "traces",
        *,
        max_files: int = 500,
    ) -> None:
        self._dir = Path(traces_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._max_files = max(10, max_files)
        self._lock = threading.RLock()
        self._traces: dict[str, RequestTrace] = {}

    @property
    def traces_dir(self) -> Path:
        return self._dir

    def start_request(
        self,
        correlation_id: str,
        *,
        method: str | None = None,
        path: str | None = None,
    ) -> RequestTrace:
        with self._lock:
            trace = RequestTrace(
                correlation_id=correlation_id,
                method=method,
                path=path,
            )
            self._traces[correlation_id] = trace
            return trace

    def get(self, correlation_id: str | None) -> RequestTrace | None:
        if not correlation_id:
            return None
        with self._lock:
            return self._traces.get(correlation_id)

    def add_span(self, correlation_id: str, span: SpanRecord) -> None:
        with self._lock:
            trace = self._traces.get(correlation_id)
            if trace is None:
                trace = RequestTrace(correlation_id=correlation_id)
                self._traces[correlation_id] = trace
            trace.spans.append(span)

    def add_log(self, correlation_id: str, record: dict[str, Any]) -> None:
        with self._lock:
            trace = self._traces.get(correlation_id)
            if trace is None:
                return
            trace.logs.append(record)

    def add_llm_call(self, correlation_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            trace = self._traces.get(correlation_id)
            if trace is None:
                trace = RequestTrace(correlation_id=correlation_id)
                self._traces[correlation_id] = trace
            trace.llm_calls.append(payload)

    def record_metric(self, correlation_id: str, name: str, value: float, **tags: str) -> None:
        with self._lock:
            trace = self._traces.get(correlation_id)
            if trace is None:
                return
            bucket = trace.metrics.setdefault(name, {"values": [], "tags": []})
            bucket["values"].append(value)
            if tags:
                bucket["tags"].append(tags)

    def finish_request(
        self,
        correlation_id: str,
        *,
        status_code: int | None = None,
    ) -> Path | None:
        with self._lock:
            trace = self._traces.pop(correlation_id, None)
        if trace is None:
            return None
        if status_code is not None:
            trace.status_code = status_code
        # Confine filename to the basename of a sanitized id (no path segments).
        safe_name = Path(correlation_id).name
        if not safe_name or safe_name != correlation_id or ".." in safe_name:
            safe_name = f"trace-{int(time.time() * 1000)}"
        path = self._dir / f"{safe_name}.json"
        path.write_text(json.dumps(trace.to_dict(), indent=2, default=str), encoding="utf-8")
        # Also append a one-line summary to traces/index.jsonl
        index_path = self._dir / "index.jsonl"
        with index_path.open("a", encoding="utf-8") as fh:
            summary = {
                "correlation_id": correlation_id,
                "path": trace.path,
                "method": trace.method,
                "status_code": trace.status_code,
                "duration_ms": trace.to_dict()["duration_ms"],
                "llm_calls": len(trace.llm_calls),
                "file": path.name,
            }
            fh.write(json.dumps(summary, default=str) + "\n")
        self._enforce_retention()
        return path

    def _enforce_retention(self) -> None:
        """Drop oldest per-request JSON files when over the retention cap."""
        try:
            files = sorted(
                (p for p in self._dir.glob("*.json") if p.name != "app.jsonl"),
                key=lambda p: p.stat().st_mtime,
            )
            overflow = len(files) - self._max_files
            for stale in files[: max(0, overflow)]:
                stale.unlink(missing_ok=True)
        except OSError:
            pass


_STORE: TraceStore | None = None
_STORE_LOCK = threading.Lock()


def get_trace_store() -> TraceStore:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = TraceStore("traces")
        return _STORE


def configure_trace_store(
    traces_dir: Path | str,
    *,
    max_files: int = 500,
) -> TraceStore:
    global _STORE
    with _STORE_LOCK:
        _STORE = TraceStore(traces_dir, max_files=max_files)
        return _STORE
