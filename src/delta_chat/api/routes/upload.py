"""POST /upload — ingest a document revision and return its PID."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, Request, status

from delta_chat.api.deps import get_pipeline, get_settings_dep
from delta_chat.api.schemas import UploadResponse
from delta_chat.config.settings import Settings
from delta_chat.services.pipeline.compare import ComparePipeline
from delta_chat.util.safety import UnsafeIdentifierError

router = APIRouter(tags=["Documents"])


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document revision",
    description=(
        "Upload a native PDF, scanned PDF, or DWG/DXF revision. "
        "Returns a PID used by `/compare`."
    ),
)
async def upload_document(
    request: Request,
    pipeline: Annotated[ComparePipeline, Depends(get_pipeline)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    file: UploadFile = File(..., description="Document bytes"),
    revision_label: str | None = Form(default=None),
    pid: str | None = Form(default=None, description="Optional stable PID override"),
) -> UploadResponse:
    # Soft size guard via Content-Length when present
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > settings.max_upload_bytes + 4096:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload exceeds max_upload_bytes={settings.max_upload_bytes}",
        )

    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload exceeds max_upload_bytes={settings.max_upload_bytes}",
        )
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    try:
        stored = pipeline.upload(
            content,
            filename=file.filename,
            revision_label=revision_label,
            pid=pid,
        )
    except (ValueError, UnsafeIdentifierError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return UploadResponse(
        pid=stored.pid,
        filename=stored.filename,
        content_type=stored.content_type or file.content_type,
        bytes=len(stored.content),
        revision_label=stored.revision_label,
    )
