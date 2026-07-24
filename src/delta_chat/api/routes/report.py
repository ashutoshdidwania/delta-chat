"""GET /report — fetch Markdown and/or JSON delta report."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse, Response

from delta_chat.api.deps import get_sessions
from delta_chat.api.schemas import DeltaCountsOut, ReportResponse
from delta_chat.services.pipeline.sessions import ComparisonStore

router = APIRouter(tags=["Reports"])


def _load_session(sessions: ComparisonStore, report_id: str):
    session = sessions.get_by_report(report_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"report_id={report_id!r} not found",
        )
    return session


def _envelope(session, *, format: str) -> ReportResponse:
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
    "/report/{report_id}",
    summary="Get a delta report",
    description=(
        "Return the delta report.\n\n"
        "- `format=markdown` → raw Markdown (`text/markdown`)\n"
        "- `format=json` → machine-readable report JSON only\n"
        "- `format=both` (default) → API envelope with both fields"
    ),
    responses={
        200: {
            "description": (
                "Markdown text, report JSON object, or envelope depending on `format`"
            ),
            "content": {
                "text/markdown": {"schema": {"type": "string"}},
                "application/json": {"schema": {"$ref": "#/components/schemas/ReportResponse"}},
            },
        }
    },
)
def get_report(
    report_id: str,
    sessions: Annotated[ComparisonStore, Depends(get_sessions)],
    format: Literal["json", "markdown", "both"] = Query(
        default="both",
        description=(
            "`markdown` = raw Markdown body; "
            "`json` = report JSON payload only; "
            "`both` = envelope with markdown + json_payload"
        ),
    ),
) -> Any:
    session = _load_session(sessions, report_id)
    report = session.report

    if format == "markdown":
        return Response(
            content=report.markdown,
            media_type="text/markdown; charset=utf-8",
        )

    if format == "json":
        return JSONResponse(content=report.json_payload)

    return _envelope(session, format=format)


@router.get(
    "/report",
    summary="Get a delta report by query parameter",
    description="Alternate REST form: `/report?report_id=...`.",
    responses={
        200: {
            "description": "Same as `/report/{report_id}`",
            "content": {
                "text/markdown": {"schema": {"type": "string"}},
                "application/json": {"schema": {"$ref": "#/components/schemas/ReportResponse"}},
            },
        }
    },
)
def get_report_query(
    sessions: Annotated[ComparisonStore, Depends(get_sessions)],
    report_id: str = Query(..., description="Report id from POST /compare"),
    format: Literal["json", "markdown", "both"] = Query(default="both"),
) -> Any:
    return get_report(report_id=report_id, sessions=sessions, format=format)
