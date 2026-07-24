"""FastAPI dependency providers — resolve collaborators from the DI container."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from delta_chat.config.container import Container
from delta_chat.config.settings import Settings
from delta_chat.services.chat.grounded import GroundedChatService
from delta_chat.services.pipeline.compare import ComparePipeline
from delta_chat.services.pipeline.sessions import ComparisonSession, ComparisonStore


def get_container(request: Request) -> Container:
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Application container is not initialized",
        )
    return container


def get_settings_dep(container: Annotated[Container, Depends(get_container)]) -> Settings:
    return container.settings


def get_pipeline(container: Annotated[Container, Depends(get_container)]) -> ComparePipeline:
    return container.pipeline


def get_sessions(container: Annotated[Container, Depends(get_container)]) -> ComparisonStore:
    return container.sessions


def get_comparison(
    comparison_id: str,
    sessions: Annotated[ComparisonStore, Depends(get_sessions)],
) -> ComparisonSession:
    session = sessions.get(comparison_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"comparison_id={comparison_id!r} not found",
        )
    return session


def get_chat_service(
    session: ComparisonSession,
    container: Container,
) -> GroundedChatService:
    return container.grounded_chat_for(session.index)
