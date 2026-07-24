"""Retry helpers for flaky OCR / layout calls."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RetryExhaustedError(RuntimeError):
    """Raised when all retry attempts fail."""

    def __init__(self, operation: str, attempts: int, last_error: BaseException) -> None:
        self.operation = operation
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(
            f"{operation} failed after {attempts} attempt(s): {last_error}"
        )


def with_retries(
    operation: str,
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.5,
    backoff_factor: float = 2.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    log: logging.Logger | None = None,
) -> T:
    """
    Execute ``fn`` with exponential backoff.

    Retries on ``retry_on`` exceptions. Non-matching exceptions propagate immediately.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    log_ = log or logger
    delay = base_delay_seconds
    last_error: BaseException | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = fn()
            if attempt > 1:
                log_.info(
                    "retry.recovered",
                    extra={"operation": operation, "attempt": attempt},
                )
            return result
        except retry_on as exc:
            last_error = exc
            log_.warning(
                "retry.failed_attempt",
                extra={
                    "operation": operation,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
            )
            if attempt >= max_attempts:
                break
            time.sleep(delay)
            delay *= backoff_factor

    assert last_error is not None
    raise RetryExhaustedError(operation, max_attempts, last_error) from last_error
