"""Health and meta routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from delta_chat.api.deps import get_container
from delta_chat.api.schemas import HealthResponse
from delta_chat.config.container import Container

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
def health(container: Annotated[Container, Depends(get_container)]) -> HealthResponse:
    return HealthResponse(status="ok", version=container.settings.app_version)
