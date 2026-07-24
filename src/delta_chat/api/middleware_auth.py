"""Optional API-key auth for mutating / sensitive routes."""

from __future__ import annotations

from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

# Public paths that never require an API key.
_PUBLIC_PATHS = {"/health", "/docs", "/redoc", "/openapi.json"}


class ApiKeyMiddleware(BaseHTTPMiddleware):
    """
    When ``api_key`` is configured, require ``X-API-Key`` (or Bearer) on non-public routes.

    When unset (local demos), requests pass through unchanged.
    """

    def __init__(self, app, *, api_key: str | None = None) -> None:  # noqa: ANN001
        super().__init__(app)
        self._api_key = (api_key or "").strip() or None

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if self._api_key is None:
            return await call_next(request)
        if request.url.path in _PUBLIC_PATHS or request.method == "OPTIONS":
            return await call_next(request)

        provided = request.headers.get("X-API-Key")
        if not provided:
            auth = request.headers.get("Authorization") or ""
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()

        if provided != self._api_key:
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key", "code": "unauthorized"},
            )
        return await call_next(request)
