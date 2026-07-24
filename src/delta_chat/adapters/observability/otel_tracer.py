"""OpenTelemetry tracer adapter + file-backed span sink under ``traces/``."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator, Mapping

from delta_chat.observability.context import get_correlation_id
from delta_chat.observability.trace_store import SpanRecord, get_trace_store
from delta_chat.ports.observability import Span, Tracer

logger = logging.getLogger(__name__)


class _PortSpan(Span):
    def __init__(self, record: SpanRecord, otel_span: Any | None = None) -> None:
        self._record = record
        self._otel = otel_span

    def set_attribute(self, key: str, value: Any) -> None:
        self._record.attributes[key] = value
        if self._otel is not None:
            try:
                self._otel.set_attribute(key, _otel_safe(value))
            except Exception:  # noqa: BLE001
                pass

    def record_exception(self, exc: BaseException) -> None:
        self._record.status = "error"
        self._record.exception = f"{type(exc).__name__}: {exc}"
        self._record.events.append(
            {"name": "exception", "type": type(exc).__name__, "message": str(exc)}
        )
        if self._otel is not None:
            try:
                self._otel.record_exception(exc)
                from opentelemetry.trace import Status, StatusCode

                self._otel.set_status(Status(StatusCode.ERROR))
            except Exception:  # noqa: BLE001
                pass


class OpenTelemetryTracer(Tracer):
    """
    Tracer port backed by OpenTelemetry when available.

    Every span is also persisted into the request ``TraceStore`` so traces land
    under ``traces/{correlation_id}.json`` without an external collector.
    """

    def __init__(self, *, service_name: str = "delta-chat") -> None:
        self._service_name = service_name
        self._otel_tracer = _build_otel_tracer(service_name)

    def start_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
    ):
        return self._span_cm(name, attributes=attributes)

    @contextmanager
    def _span_cm(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[Span]:
        correlation_id = get_correlation_id() or f"local-{uuid.uuid4().hex[:12]}"
        start_ns = time.time_ns()
        span_id = uuid.uuid4().hex[:16]
        trace_id = correlation_id.replace("-", "")[:32].ljust(32, "0")
        record = SpanRecord(
            name=name,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=None,
            start_time_ns=start_ns,
            attributes=dict(attributes or {}),
        )
        record.attributes.setdefault("correlation_id", correlation_id)

        otel_cm = None
        otel_span = None
        if self._otel_tracer is not None:
            otel_cm = self._otel_tracer.start_as_current_span(name)
            otel_span = otel_cm.__enter__()
            for key, value in record.attributes.items():
                try:
                    otel_span.set_attribute(key, _otel_safe(value))
                except Exception:  # noqa: BLE001
                    pass

        port_span = _PortSpan(record, otel_span)
        try:
            yield port_span
        except Exception as exc:
            port_span.record_exception(exc)
            raise
        finally:
            record.end_time_ns = time.time_ns()
            get_trace_store().add_span(correlation_id, record)
            get_trace_store().record_metric(
                correlation_id,
                f"span.{name}.latency_ms",
                record.duration_ms or 0.0,
            )
            if otel_cm is not None:
                otel_cm.__exit__(None, None, None)
            logger.debug(
                "span.finished",
                extra={
                    "span": name,
                    "duration_ms": record.duration_ms,
                    "status": record.status,
                    "correlation_id": correlation_id,
                },
            )


def _build_otel_tracer(service_name: str) -> Any | None:
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        current = trace.get_tracer_provider()
        # Install once — subsequent setups (tests) reuse the existing provider.
        if not isinstance(current, TracerProvider):
            provider = TracerProvider(
                resource=Resource.create({"service.name": service_name})
            )
            # No-op exporter — spans persist via TraceStore; keep SDK for API parity.
            provider.add_span_processor(SimpleSpanProcessor(_NoopExporter()))
            trace.set_tracer_provider(provider)
        return trace.get_tracer(service_name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("otel.unavailable", extra={"error": str(exc)})
        return None


class _NoopExporter:
    def export(self, spans):  # noqa: ANN001
        return 0

    def shutdown(self) -> None:
        return None


def _otel_safe(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)
