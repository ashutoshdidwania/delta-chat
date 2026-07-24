"""Request-scoped correlation context (contextvars)."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

_correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)
_request_path: ContextVar[str | None] = ContextVar("request_path", default=None)
_extra: ContextVar[dict[str, Any]] = ContextVar("obs_extra", default={})


def get_correlation_id() -> str | None:
    return _correlation_id.get()


def set_correlation_id(value: str | None) -> None:
    _correlation_id.set(value)


def get_request_path() -> str | None:
    return _request_path.get()


def set_request_path(value: str | None) -> None:
    _request_path.set(value)


def bind_extra(**fields: Any) -> None:
    current = dict(_extra.get() or {})
    current.update({k: v for k, v in fields.items() if v is not None})
    _extra.set(current)


def get_extra() -> dict[str, Any]:
    return dict(_extra.get() or {})


def clear_context() -> None:
    _correlation_id.set(None)
    _request_path.set(None)
    _extra.set({})
