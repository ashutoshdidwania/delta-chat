"""Structured JSON logging → stdout + traces/app.jsonl (+ per-request buffer)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from delta_chat.observability.context import get_correlation_id, get_extra, get_request_path
from delta_chat.observability.trace_store import get_trace_store
from delta_chat.ports.observability import StructuredLogger


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": get_correlation_id(),
            "path": get_request_path(),
        }
        payload.update(get_extra())
        # Flatten standard `extra=` keys that aren't LogRecord builtins
        reserved = set(logging.makeLogRecord({}).__dict__.keys()) | {
            "message",
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "taskName",
            "name",
        }
        for key, value in record.__dict__.items():
            if key not in reserved and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class _TraceLogHandler(logging.Handler):
    """Mirror log records into the active request trace + app.jsonl."""

    def __init__(self, traces_dir: Path) -> None:
        super().__init__()
        self._jsonl = traces_dir / "app.jsonl"
        traces_dir.mkdir(parents=True, exist_ok=True)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
            with self._jsonl.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            cid = get_correlation_id()
            if cid:
                get_trace_store().add_log(cid, json.loads(line))
        except Exception:  # noqa: BLE001
            self.handleError(record)


def configure_json_logging(
    *,
    traces_dir: Path | str = "traces",
    level: int = logging.INFO,
) -> None:
    traces_path = Path(traces_dir)
    traces_path.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)

    formatter = JsonLogFormatter()

    # Replace existing handlers to avoid duplicate plain-text logs
    for handler in list(root.handlers):
        root.removeHandler(handler)

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    file_handler = _TraceLogHandler(traces_path)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)


# LogRecord reserves these; callers often want them as structured fields.
_RESERVED_RENAMES = {
    "filename": "source_filename",
    "name": "field_name",
    "module": "module_name",
    "msg": "msg_field",
    "args": "args_field",
    "pathname": "pathname_field",
    "lineno": "line_no",
    "funcName": "func_name",
    "created": "created_ts",
    "thread": "thread_id",
    "process": "process_id",
    "message": "message_field",
    "levelname": "level_name_field",
    "levelno": "level_no",
    "exc_info": "exc_info_field",
    "stack_info": "stack_info_field",
    "threadName": "thread_name",
    "processName": "process_name",
    "taskName": "task_name",
}


def sanitize_log_extra(fields: dict[str, Any]) -> dict[str, Any]:
    """Rename keys that would collide with ``logging.LogRecord`` attributes."""
    out: dict[str, Any] = {}
    for key, value in fields.items():
        out[_RESERVED_RENAMES.get(key, key)] = value
    return out


class JsonStructuredLogger(StructuredLogger):
    def __init__(self, name: str = "delta_chat", **bound: Any) -> None:
        self._logger = logging.getLogger(name)
        self._bound = dict(bound)

    def bind(self, **fields: Any) -> StructuredLogger:
        merged = {**self._bound, **fields}
        return JsonStructuredLogger(self._logger.name, **merged)

    def debug(self, message: str, **fields: Any) -> None:
        self._logger.debug(message, extra=sanitize_log_extra({**self._bound, **fields}))

    def info(self, message: str, **fields: Any) -> None:
        self._logger.info(message, extra=sanitize_log_extra({**self._bound, **fields}))

    def warning(self, message: str, **fields: Any) -> None:
        self._logger.warning(message, extra=sanitize_log_extra({**self._bound, **fields}))

    def error(self, message: str, **fields: Any) -> None:
        self._logger.error(message, extra=sanitize_log_extra({**self._bound, **fields}))
