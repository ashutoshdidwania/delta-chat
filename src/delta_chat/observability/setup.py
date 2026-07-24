"""Observability bootstrap — JSON logs, OTel tracer, metrics, trace directory."""

from __future__ import annotations

from pathlib import Path

from delta_chat.adapters.observability.llm_telemetry import TelemetryLLMProvider
from delta_chat.adapters.observability.metrics import InMemoryMetrics
from delta_chat.adapters.observability.otel_tracer import OpenTelemetryTracer
from delta_chat.observability.json_logging import JsonStructuredLogger, configure_json_logging
from delta_chat.observability.trace_store import TraceStore, configure_trace_store
from delta_chat.ports.llm import LLMProvider
from delta_chat.ports.observability import Metrics, StructuredLogger, Tracer


def setup_observability(
    *,
    traces_dir: Path | str = "traces",
    service_name: str = "delta-chat",
    max_trace_files: int = 500,
) -> tuple[Tracer, Metrics, StructuredLogger, TraceStore]:
    traces_path = Path(traces_dir)
    traces_path.mkdir(parents=True, exist_ok=True)
    store = configure_trace_store(traces_path, max_files=max_trace_files)
    configure_json_logging(traces_dir=traces_path)
    tracer: Tracer = OpenTelemetryTracer(service_name=service_name)
    metrics: Metrics = InMemoryMetrics()
    slog: StructuredLogger = JsonStructuredLogger(service_name)
    return tracer, metrics, slog, store


def wrap_llm(
    llm: LLMProvider,
    *,
    tracer: Tracer,
    metrics: Metrics | None = None,
) -> LLMProvider:
    return TelemetryLLMProvider(llm, tracer=tracer, metrics=metrics)
