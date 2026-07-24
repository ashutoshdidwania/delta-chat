"""Path / identifier sanitization for filesystem and trace safety."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

_SAFE_PID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_CORRELATION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ALLOWED_UPLOAD_SUFFIXES = {".pdf", ".dwg", ".dxf", ".bin"}


class UnsafeIdentifierError(ValueError):
    """Raised when a PID, filename, or correlation id is unsafe."""


def validate_pid(pid: str) -> str:
    if not pid or not _SAFE_PID_RE.match(pid):
        raise UnsafeIdentifierError(
            f"Invalid pid={pid!r}; expected 1–64 chars of [A-Za-z0-9._-]"
        )
    return pid


def sanitize_filename(filename: str | None, *, fallback_stem: str) -> str:
    """
    Return a basename-only filename with an allowed suffix.

    Rejects path separators and ``..`` components.
    """
    validate_pid(fallback_stem)
    if not filename:
        return f"{fallback_stem}.bin"
    name = Path(filename).name  # strips directories
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        return f"{fallback_stem}.bin"
    suffix = Path(name).suffix.lower()
    if suffix not in _ALLOWED_UPLOAD_SUFFIXES:
        suffix = ".bin"
    # Keep a short stem of safe chars only
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)[:48] or fallback_stem
    return f"{stem}{suffix}"


def sanitize_correlation_id(raw: str | None) -> str:
    """Accept client request ids only when safe; otherwise mint a UUID."""
    if raw and _SAFE_CORRELATION_RE.match(raw) and ".." not in raw:
        return raw
    return str(uuid.uuid4())


def assert_relative_to(path: Path, root: Path) -> Path:
    """Resolve ``path`` and ensure it stays under ``root``."""
    root_resolved = root.resolve()
    resolved = path.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise UnsafeIdentifierError(
            f"Path {resolved} escapes store root {root_resolved}"
        ) from exc
    return resolved
