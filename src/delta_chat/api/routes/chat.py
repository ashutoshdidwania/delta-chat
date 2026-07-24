"""POST /chat — grounded question answering over a comparison."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from delta_chat.api.deps import get_container, get_sessions
from delta_chat.api.schemas import ChatRequest, ChatResponse, CitationOut
from delta_chat.config.container import Container
from delta_chat.domain.errors import LLMError
from delta_chat.services.pipeline.sessions import ComparisonStore

router = APIRouter(tags=["Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a grounded question",
    description=(
        "Retrieve evidence from both revisions and the delta report, then answer "
        "with mandatory citations. Unsupported questions return "
        "`I could not find supporting evidence.`"
    ),
)
def chat(
    body: ChatRequest,
    sessions: Annotated[ComparisonStore, Depends(get_sessions)],
    container: Annotated[Container, Depends(get_container)],
) -> ChatResponse:
    session = sessions.get(body.comparison_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"comparison_id={body.comparison_id!r} not found",
        )

    service = container.grounded_chat_for(session.index)
    try:
        answer = service.ask(body.question)
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except NotImplementedError as exc:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=str(exc),
        ) from exc

    return ChatResponse(
        comparison_id=body.comparison_id,
        question=body.question,
        answer=answer.answer,
        grounded=answer.grounded,
        refusal_reason=answer.refusal_reason,
        citations=[
            CitationOut(
                source=c.source.value,
                pid=c.pid,
                page=c.page,
                change_id=c.change_id,
                excerpt=c.excerpt,
                confidence=c.confidence,
            )
            for c in answer.citations
        ],
        model_name=answer.model_name,
    )
