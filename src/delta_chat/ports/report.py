"""Report + markup ports."""

from __future__ import annotations

from abc import ABC, abstractmethod

from delta_chat.domain.delta import DeltaResult
from delta_chat.domain.document import CanonicalDocument
from delta_chat.domain.report import DeltaReport


class ReportRenderer(ABC):
    """Produce human-readable Markdown and machine-parseable JSON."""

    @abstractmethod
    def render(self, delta: DeltaResult) -> DeltaReport:
        raise NotImplementedError


class MarkupRenderer(ABC):
    """Bonus: overlay delta regions onto a document page → annotated bytes."""

    @abstractmethod
    def render(
        self,
        document: CanonicalDocument,
        delta: DeltaResult,
        *,
        page_number: int | None = None,
    ) -> bytes:
        raise NotImplementedError
