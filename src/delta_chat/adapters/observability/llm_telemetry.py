"""LLM provider wrapper — records latency, tokens, and estimated cost."""

from __future__ import annotations

import logging
import time
from typing import Any, Sequence

from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.observability.context import get_correlation_id
from delta_chat.observability.trace_store import get_trace_store
from delta_chat.ports.llm import LLMProvider, LLMProviderName
from delta_chat.ports.observability import Metrics, Tracer

logger = logging.getLogger(__name__)


class TelemetryLLMProvider(LLMProvider):
    """
    Decorator over any ``LLMProvider``.

    Emits an OTel/port span ``llm.complete`` and appends a structured LLM call
    record (tokens, cost, latency_ms) into the request trace JSON.
    """

    def __init__(
        self,
        inner: LLMProvider,
        *,
        tracer: Tracer,
        metrics: Metrics | None = None,
    ) -> None:
        self._inner = inner
        self._tracer = tracer
        self._metrics = metrics

    @property
    def inner(self) -> LLMProvider:
        """Underlying provider (unwrapped)."""
        return self._inner

    @property
    def name(self) -> LLMProviderName:
        return self._inner.name

    @property
    def default_model(self) -> str:
        return self._inner.default_model

    def ping(self) -> bool:
        return self._inner.ping()

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        resolved_model = model or self._inner.default_model
        started = time.perf_counter()
        with self._tracer.start_span(
            "llm.complete",
            attributes={
                "llm.provider": self._inner.name.value,
                "llm.model": resolved_model,
                "llm.message_count": len(messages),
            },
        ) as span:
            try:
                response = self._inner.complete(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra=extra,
                )
            except Exception as exc:
                span.record_exception(exc)
                latency_ms = round((time.perf_counter() - started) * 1000, 3)
                self._record_call(
                    model=resolved_model,
                    latency_ms=latency_ms,
                    error=str(exc),
                )
                raise

            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            span.set_attribute("llm.prompt_tokens", response.prompt_tokens)
            span.set_attribute("llm.completion_tokens", response.completion_tokens)
            span.set_attribute("llm.total_tokens", response.total_tokens)
            span.set_attribute("llm.estimated_cost_usd", response.estimated_cost_usd)
            span.set_attribute("llm.latency_ms", latency_ms)

            if self._metrics is not None:
                self._metrics.histogram("llm.latency_ms", latency_ms, tags={"model": response.model})
                self._metrics.increment(
                    "llm.tokens",
                    float(response.total_tokens),
                    tags={"model": response.model},
                )
                if response.estimated_cost_usd is not None:
                    self._metrics.increment(
                        "llm.cost_usd",
                        float(response.estimated_cost_usd),
                        tags={"model": response.model},
                    )

            self._record_call(
                model=response.model,
                latency_ms=latency_ms,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
                estimated_cost_usd=response.estimated_cost_usd,
            )
            logger.info(
                "llm.complete",
                extra={
                    "provider": self._inner.name.value,
                    "model": response.model,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "total_tokens": response.total_tokens,
                    "estimated_cost_usd": response.estimated_cost_usd,
                    "latency_ms": latency_ms,
                },
            )
            return response

    def _record_call(self, **payload: Any) -> None:
        cid = get_correlation_id()
        if not cid:
            return
        get_trace_store().add_llm_call(
            cid,
            {
                "provider": self._inner.name.value,
                **payload,
            },
        )
