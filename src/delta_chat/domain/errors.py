"""Domain / port-level errors shared across adapters and API."""

from __future__ import annotations


class DeltaChatError(Exception):
    """Base application error."""


class LLMError(DeltaChatError):
    """Provider-agnostic LLM failure (timeouts, auth, rate limits, etc.)."""


class IngestError(DeltaChatError):
    """Document ingest / format adapter failure."""
