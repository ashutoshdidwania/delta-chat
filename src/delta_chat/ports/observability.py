"""Observability ports — tracing, metrics, structured logging."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Any, Mapping


class Span(ABC):
    @abstractmethod
    def set_attribute(self, key: str, value: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def record_exception(self, exc: BaseException) -> None:
        raise NotImplementedError


class Tracer(ABC):
    @abstractmethod
    def start_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[Span]:
        raise NotImplementedError


class Metrics(ABC):
    @abstractmethod
    def increment(
        self,
        name: str,
        value: float = 1.0,
        *,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def histogram(
        self,
        name: str,
        value: float,
        *,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        raise NotImplementedError


class StructuredLogger(ABC):
    @abstractmethod
    def bind(self, **fields: Any) -> StructuredLogger:
        """Return a child logger with extra fields (e.g. request_id)."""
        raise NotImplementedError

    @abstractmethod
    def debug(self, message: str, **fields: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def info(self, message: str, **fields: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def warning(self, message: str, **fields: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def error(self, message: str, **fields: Any) -> None:
        raise NotImplementedError
