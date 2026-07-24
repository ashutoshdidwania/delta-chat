"""Observability unit tests — JSON logs, correlation, LLM telemetry, traces/."""

from __future__ import annotations

import json
from pathlib import Path

from delta_chat.adapters.observability.llm_telemetry import TelemetryLLMProvider
from delta_chat.adapters.observability.metrics import InMemoryMetrics
from delta_chat.adapters.observability.otel_tracer import OpenTelemetryTracer
from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.observability.context import clear_context, set_correlation_id
from delta_chat.observability.json_logging import configure_json_logging
from delta_chat.observability.setup import setup_observability
from delta_chat.observability.trace_store import configure_trace_store
from delta_chat.ports.llm import LLMProvider, LLMProviderName


class _FakeLLM(LLMProvider):
    @property
    def name(self) -> LLMProviderName:
        return LLMProviderName.OPENAI

    @property
    def default_model(self) -> str:
        return "fake"

    def complete(self, messages, **kwargs):  # noqa: ANN001
        return LLMResponse(
            content="ok [1]",
            model="fake",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            estimated_cost_usd=0.0001,
        )


def test_trace_store_writes_json(tmp_path: Path) -> None:
    store = configure_trace_store(tmp_path / "traces")
    cid = "corr-test-001"
    store.start_request(cid, method="POST", path="/compare")
    set_correlation_id(cid)
    tracer = OpenTelemetryTracer(service_name="test")
    with tracer.start_span("pipeline.compare", attributes={"base_pid": "a"}) as span:
        span.set_attribute("delta.total", 3)
        with tracer.start_span("delta.align"):
            pass
    path = store.finish_request(cid, status_code=201)
    clear_context()
    assert path is not None and path.exists()
    payload = json.loads(path.read_text())
    assert payload["correlation_id"] == cid
    assert payload["http"]["status_code"] == 201
    names = [s["name"] for s in payload["spans"]]
    assert "pipeline.compare" in names
    assert "delta.align" in names
    assert payload["spans"][0]["duration_ms"] is not None


def test_llm_telemetry_records_tokens_cost_latency(tmp_path: Path) -> None:
    store = configure_trace_store(tmp_path / "traces")
    cid = "corr-llm-002"
    store.start_request(cid, method="POST", path="/chat")
    set_correlation_id(cid)
    tracer = OpenTelemetryTracer(service_name="test")
    metrics = InMemoryMetrics()
    llm = TelemetryLLMProvider(_FakeLLM(), tracer=tracer, metrics=metrics)
    result = llm.complete([ChatMessage(role="user", content="hi")])
    assert result.total_tokens == 15
    path = store.finish_request(cid, status_code=200)
    clear_context()
    payload = json.loads(path.read_text())
    assert payload["llm_calls"]
    call = payload["llm_calls"][0]
    assert call["prompt_tokens"] == 10
    assert call["completion_tokens"] == 5
    assert call["total_tokens"] == 15
    assert call["estimated_cost_usd"] == 0.0001
    assert call["latency_ms"] >= 0
    assert "llm.complete" in [s["name"] for s in payload["spans"]]
    assert metrics.histograms["llm.latency_ms"]


def test_json_logging_writes_app_jsonl(tmp_path: Path) -> None:
    traces = tmp_path / "traces"
    configure_trace_store(traces)
    configure_json_logging(traces_dir=traces)
    import logging

    set_correlation_id("corr-log-003")
    logging.getLogger("test.obs").info("hello", extra={"stage": "upload"})
    clear_context()
    jsonl = traces / "app.jsonl"
    assert jsonl.exists()
    line = jsonl.read_text().strip().splitlines()[-1]
    record = json.loads(line)
    assert record["message"] == "hello"
    assert record["correlation_id"] == "corr-log-003"
    assert record["stage"] == "upload"


def test_setup_observability_smoke(tmp_path: Path) -> None:
    tracer, metrics, slog, store = setup_observability(
        traces_dir=tmp_path / "traces",
        service_name="delta-chat-test",
    )
    assert store.traces_dir.exists()
    slog.info("boot")
    metrics.increment("requests")
    assert metrics.counters["requests"] == 1.0
