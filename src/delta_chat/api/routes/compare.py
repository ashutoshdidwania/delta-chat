"""POST /compare — compute delta between two uploaded revisions."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from delta_chat.adapters.ingest.exceptions import (
    AdapterError,
    DocumentNotFoundError,
    UnsupportedFormatError,
)
from delta_chat.api.deps import get_pipeline
from delta_chat.api.schemas import CompareRequest, CompareResponse, DeltaCountsOut
from delta_chat.services.pipeline.compare import ComparePipeline

router = APIRouter(tags=["Compare"])


@router.post(
    "/compare",
    response_model=CompareResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Compare two document revisions",
    description=(
        "Ingest base + revised PIDs, compute alignment/delta, generate the report, "
        "and index evidence for grounded chat."
    ),
)
def compare_documents(
    body: CompareRequest,
    pipeline: Annotated[ComparePipeline, Depends(get_pipeline)],
) -> CompareResponse:
    if body.base_pid == body.revised_pid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="base_pid and revised_pid must differ",
        )
    try:
        session = pipeline.compare(body.base_pid, body.revised_pid)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except AdapterError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    counts = session.delta.counts
    summary = None
    if session.report.summary is not None:
        summary = session.report.summary.headline

    return CompareResponse(
        comparison_id=session.comparison_id,
        report_id=session.report_id,
        base_pid=session.base_pid,
        revised_pid=session.revised_pid,
        counts=DeltaCountsOut(
            added=counts.added,
            removed=counts.removed,
            modified=counts.modified,
            moved=counts.moved,
            total=counts.total,
        ),
        summary=summary,
        links={
            "report": f"/report/{session.report_id}",
            "report_markdown": f"/report/{session.report_id}?format=markdown",
            "report_json": f"/report/{session.report_id}?format=json",
            "chat": "/chat",
        },
    )
