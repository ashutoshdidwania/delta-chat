"""FastAPI application factory — OpenAPI at `/docs`, REST under `/`."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from delta_chat.api.middleware_auth import ApiKeyMiddleware
from delta_chat.api.routes import chat, compare, health, report, upload
from delta_chat.config.container import Container, build_container
from delta_chat.config.settings import Settings, get_settings
from delta_chat.observability.middleware import ObservabilityMiddleware

logger = logging.getLogger(__name__)


def create_app(
    *,
    settings: Settings | None = None,
    container: Container | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    resolved_container = container or build_container(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = resolved_container
        logger.info(
            "app.startup",
            extra={
                "version": resolved_settings.app_version,
                "llm_provider": resolved_settings.llm_provider.value,
                "traces_dir": str(resolved_settings.traces_dir),
                "api_key_required": bool(resolved_settings.api_key),
            },
        )
        yield
        logger.info("app.shutdown")

    app = FastAPI(
        title="Delta Chat API",
        description=(
            "Document delta & grounded chat API.\n\n"
            "Typical flow:\n"
            "1. `POST /upload` (base)\n"
            "2. `POST /upload` (revised)\n"
            "3. `POST /compare`\n"
            "4. `GET /report/{report_id}`\n"
            "5. `POST /chat`\n\n"
            "Observability: JSON logs + per-request traces under `traces/` "
            "(correlation via `X-Request-ID`).\n"
            "When `API_KEY` is set, send `X-API-Key` on non-public routes."
        ),
        version=resolved_settings.app_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    origins = resolved_settings.cors_origin_list()
    allow_credentials = origins != ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(ApiKeyMiddleware, api_key=resolved_settings.api_key)
    app.add_middleware(
        ObservabilityMiddleware,
        tracer=resolved_container.tracer,
    )

    app.include_router(health.router)
    app.include_router(upload.router)
    app.include_router(compare.router)
    app.include_router(report.router)
    app.include_router(chat.router)

    app.state.container = resolved_container
    return app


app = create_app()
