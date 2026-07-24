"""Ingestion / adapter exceptions."""

from __future__ import annotations


class AdapterError(Exception):
    """Base error for format adapters."""


class DocumentNotFoundError(AdapterError):
    """PID could not be resolved to bytes."""


class UnsupportedFormatError(AdapterError):
    """Document format is not handled by this adapter."""


class ExtractionError(AdapterError):
    """Failed to extract content from a document."""
