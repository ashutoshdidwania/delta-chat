"""GET /report — fetch Markdown and/or JSON delta report."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status

from delta_chat.api.deps import get_sessions
from delta_chat.api.schemas import DeltaCountsOut, ReportResponse
from delta_chat.services.pipeline.sessions import ComparisonStore

router = APIRouter(tags=["Reports"])


@router.get(
    "/report/{report_id}",
    response_model=ReportResponse,
    summary="Get a delta report",
    description="Return the human-readable Markdown and/or machine-readable JSON report.",
)
def get_report(
    report_id: str,
    sessions: Annotated[ComparisonStore, Depends(get_sessions)],
    format: Literal["json", "markdown", "both"] = Query(
        default="both",
        description="Response payload format",
    ),
) -> ReportResponse:
    session = sessions.get_by_report(report_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"report_id={report_id!r} not found",
        )

    report = session.report
    counts = session.delta.counts
    return ReportResponse(
        report_id=session.report_id,
        comparison_id=session.comparison_id,
        base_pid=session.base_pid,
        revised_pid=session.revised_pid,
        format=format,
        markdown=report.markdown if format in {"markdown", "both"} else None,
        json_payload=report.json_payload if format in {"json", "both"} else None,
        summary=report.summary.model_dump() if report.summary else None,
        counts=DeltaCountsOut(
            added=counts.added,
            removed=counts.removed,
            modified=counts.modified,
            moved=counts.moved,
            total=counts.total,
        ),
    )


@router.get(
    "/report",
    response_model=ReportResponse,
    summary="Get a delta report by query parameter",
    description="Alternate REST form: `/report?report_id=...`.",
)
def get_report_query(
    sessions: Annotated[ComparisonStore, Depends(get_sessions)],
    report_id: str = Query(..., description="Report id from POST /compare"),
    format: Literal["json", "markdown", "both"] = Query(default="both"),
) -> ReportResponse:
    return get_report(report_id=report_id, sessions=sessions, format=format)
