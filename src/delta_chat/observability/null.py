"""Null tracer used when observability is not injected."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping

from delta_chat.ports.observability import Span, Tracer


class NullSpan(Span):
    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        return None


class NullTracer(Tracer):
    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[Span]:
        yield NullSpan()
