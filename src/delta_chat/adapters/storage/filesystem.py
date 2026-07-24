"""Filesystem-backed document store for PID → bytes resolution."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from delta_chat.adapters.ingest.exceptions import AdapterError, DocumentNotFoundError
from delta_chat.domain.document import DocumentBytes
from delta_chat.ports.ingest import DocumentStore
from delta_chat.util.safety import (
    UnsafeIdentifierError,
    assert_relative_to,
    sanitize_filename,
    validate_pid,
)

logger = logging.getLogger(__name__)


class FilesystemDocumentStore(DocumentStore):
    """
    Resolves PIDs via an explicit path map and/or a root directory.

    All paths are confined under ``root`` (when set). PIDs must match a
    strict allowlist to prevent path traversal / LFI.
    """

    _EXTENSIONS = (".pdf", ".dwg", ".dxf", ".PDF", ".DWG", ".DXF", ".bin")

    def __init__(
        self,
        *,
        root: Path | str | None = None,
        registry: dict[str, Path | str] | None = None,
    ) -> None:
        self._root = Path(root).resolve() if root is not None else None
        self._registry: dict[str, Path] = {}
        for pid, path in (registry or {}).items():
            self.register(pid, path)

    def register(self, pid: str, path: Path | str) -> None:
        validate_pid(pid)
        resolved = Path(path).resolve()
        if self._root is not None:
            assert_relative_to(resolved, self._root)
        self._registry[pid] = resolved

    def resolve(self, pid: str) -> DocumentBytes:
        try:
            validate_pid(pid)
        except UnsafeIdentifierError as exc:
            raise DocumentNotFoundError(str(exc)) from exc

        path = self._locate(pid)
        if path is None or not path.is_file():
            logger.error("document_not_found", extra={"pid": pid})
            raise DocumentNotFoundError(f"No document found for pid={pid!r}")

        content = path.read_bytes()
        logger.info(
            "document_loaded",
            extra={"pid": pid, "path": str(path), "bytes": len(content)},
        )
        return DocumentBytes(
            pid=pid,
            content=content,
            filename=path.name,
            content_type=_guess_content_type(path),
            extra={"path": str(path.resolve())},
        )

    def put(
        self,
        pid: str,
        content: bytes,
        *,
        filename: str | None = None,
        content_type: str | None = None,
        revision_label: str | None = None,
    ) -> DocumentBytes:
        if self._root is None:
            raise AdapterWriteError("FilesystemDocumentStore.root is required for put()")
        validate_pid(pid)
        name = sanitize_filename(filename, fallback_stem=pid)
        dest = assert_relative_to(self._root / name, self._root)
        # Avoid collisions: if client name collides, namespace under pid.
        if dest.exists() and self._registry.get(pid) != dest:
            suffix = Path(name).suffix or ".bin"
            dest = assert_relative_to(self._root / f"{pid}{suffix}", self._root)
            name = dest.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        self._registry[pid] = dest
        logger.info(
            "document_stored",
            extra={"pid": pid, "path": str(dest), "bytes": len(content)},
        )
        return DocumentBytes(
            pid=pid,
            content=content,
            filename=name,
            content_type=content_type,
            revision_label=revision_label,
            extra={
                "path": str(dest.resolve()),
                "sha256": hashlib.sha256(content).hexdigest(),
            },
        )

    def _locate(self, pid: str) -> Path | None:
        if pid in self._registry:
            path = self._registry[pid]
            if self._root is not None:
                try:
                    assert_relative_to(path, self._root)
                except UnsafeIdentifierError:
                    return None
            return path
        if self._root is None:
            return None
        for candidate_name in (pid, *(f"{pid}{ext}" for ext in self._EXTENSIONS)):
            try:
                candidate = assert_relative_to(self._root / candidate_name, self._root)
            except UnsafeIdentifierError:
                continue
            if candidate.is_file():
                return candidate
        return None


class AdapterWriteError(AdapterError):
    """Raised when the store cannot persist bytes."""


def _guess_content_type(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix == ".dwg":
        return "application/acad"
    if suffix == ".dxf":
        return "image/vnd.dxf"
    return None
