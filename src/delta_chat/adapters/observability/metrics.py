"""In-memory metrics adapter — also mirrored into the request trace file."""

from __future__ import annotations

from typing import Mapping

from delta_chat.observability.context import get_correlation_id
from delta_chat.observability.trace_store import get_trace_store
from delta_chat.ports.observability import Metrics


class InMemoryMetrics(Metrics):
    def __init__(self) -> None:
        self.counters: dict[str, float] = {}
        self.histograms: dict[str, list[float]] = {}

    def increment(
        self,
        name: str,
        value: float = 1.0,
        *,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        self.counters[name] = self.counters.get(name, 0.0) + value
        cid = get_correlation_id()
        if cid:
            get_trace_store().record_metric(cid, name, value, **(tags or {}))

    def histogram(
        self,
        name: str,
        value: float,
        *,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        self.histograms.setdefault(name, []).append(value)
        cid = get_correlation_id()
        if cid:
            get_trace_store().record_metric(cid, name, value, **(tags or {}))
