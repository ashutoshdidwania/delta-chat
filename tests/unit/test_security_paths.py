"""Security / path confinement tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_chat.adapters.ingest.exceptions import DocumentNotFoundError
from delta_chat.adapters.storage.filesystem import FilesystemDocumentStore
from delta_chat.util.safety import (
    UnsafeIdentifierError,
    sanitize_correlation_id,
    sanitize_filename,
    validate_pid,
)


def test_reject_path_traversal_pid(tmp_path: Path) -> None:
    store = FilesystemDocumentStore(root=tmp_path)
    with pytest.raises(DocumentNotFoundError):
        store.resolve("../etc/passwd")
    with pytest.raises(DocumentNotFoundError):
        store.resolve("/etc/passwd")


def test_upload_confines_filename(tmp_path: Path) -> None:
    store = FilesystemDocumentStore(root=tmp_path)
    stored = store.put("pid-abc123", b"%PDF-1.4", filename="../../evil.pdf")
    assert ".." not in stored.filename
    assert (tmp_path / stored.filename).is_file()
    assert stored.extra["path"].startswith(str(tmp_path.resolve()))


def test_sanitize_correlation_id_blocks_traversal() -> None:
    assert sanitize_correlation_id("../../tmp/x") != "../../tmp/x"
    assert ".." not in sanitize_correlation_id("../../tmp/x")
    safe = sanitize_correlation_id("req-abc_123")
    assert safe == "req-abc_123"


def test_validate_pid() -> None:
    assert validate_pid("pid-abc") == "pid-abc"
    with pytest.raises(UnsafeIdentifierError):
        validate_pid("../x")
    with pytest.raises(UnsafeIdentifierError):
        validate_pid("a/b")


def test_sanitize_filename() -> None:
    assert sanitize_filename("../../x.pdf", fallback_stem="pid-1") == "x.pdf"
    assert sanitize_filename("note.exe", fallback_stem="pid-1").endswith(".bin")
