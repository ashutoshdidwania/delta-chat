"""Observability adapters."""

__all__ = [
    "InMemoryMetrics",
    "OpenTelemetryTracer",
    "TelemetryLLMProvider",
]


def __getattr__(name: str):
    if name == "TelemetryLLMProvider":
        from delta_chat.adapters.observability.llm_telemetry import TelemetryLLMProvider

        return TelemetryLLMProvider
    if name == "InMemoryMetrics":
        from delta_chat.adapters.observability.metrics import InMemoryMetrics

        return InMemoryMetrics
    if name == "OpenTelemetryTracer":
        from delta_chat.adapters.observability.otel_tracer import OpenTelemetryTracer

        return OpenTelemetryTracer
    raise AttributeError(name)
