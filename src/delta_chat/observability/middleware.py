"""FastAPI middleware — correlation ID, request timing, trace flush to ``traces/``."""

from __future__ import annotations

import logging
import time
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from delta_chat.observability.context import (
    clear_context,
    set_correlation_id,
    set_request_path,
)
from delta_chat.observability.trace_store import get_trace_store
from delta_chat.ports.observability import Tracer
from delta_chat.util.safety import sanitize_correlation_id

logger = logging.getLogger(__name__)

CORRELATION_HEADER = "X-Request-ID"


class ObservabilityMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, *, tracer: Tracer | None = None) -> None:  # noqa: ANN001
        super().__init__(app)
        self._tracer = tracer

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        raw = request.headers.get(CORRELATION_HEADER)
        correlation_id = sanitize_correlation_id(raw)
        set_correlation_id(correlation_id)
        set_request_path(request.url.path)
        store = get_trace_store()
        store.start_request(
            correlation_id,
            method=request.method,
            path=request.url.path,
        )

        started = time.perf_counter()
        status_code = 500
        try:
            if self._tracer is not None:
                with self._tracer.start_span(
                    "http.request",
                    attributes={
                        "http.method": request.method,
                        "http.route": request.url.path,
                        "correlation_id": correlation_id,
                    },
                ) as span:
                    response = await call_next(request)
                    status_code = response.status_code
                    span.set_attribute("http.status_code", status_code)
            else:
                response = await call_next(request)
                status_code = response.status_code
        except Exception:
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            logger.exception(
                "http.request.error",
                extra={
                    "correlation_id": correlation_id,
                    "method": request.method,
                    "path": request.url.path,
                    "latency_ms": latency_ms,
                },
            )
            store.finish_request(correlation_id, status_code=500)
            clear_context()
            raise

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        response.headers[CORRELATION_HEADER] = correlation_id
        response.headers["X-Response-Time-ms"] = str(latency_ms)
        logger.info(
            "http.request",
            extra={
                "correlation_id": correlation_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "latency_ms": latency_ms,
            },
        )
        store.record_metric(correlation_id, "http.latency_ms", latency_ms)
        store.finish_request(correlation_id, status_code=status_code)
        clear_context()
        return response
