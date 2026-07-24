"""Delta engine ports — align, classify, score (independently testable)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from delta_chat.domain.delta import Alignment, AlignmentResult, Delta
from delta_chat.domain.document import CanonicalDocument


class ContentAligner(ABC):
    """Match content units between base and revised canonical documents."""

    @abstractmethod
    def align(
        self,
        base: CanonicalDocument,
        revised: CanonicalDocument,
    ) -> list[Alignment]:
        raise NotImplementedError


class ChangeClassifier(ABC):
    """Turn alignments into typed add/remove/modify/move deltas."""

    @abstractmethod
    def classify(
        self,
        alignments: list[Alignment],
        base: CanonicalDocument | None = None,
        revised: CanonicalDocument | None = None,
    ) -> list[Delta]:
        raise NotImplementedError


class ConfidenceScorer(ABC):
    """Assign a confidence in [0, 1] given delta + alignment evidence."""

    @abstractmethod
    def score(self, delta: Delta, evidence: dict[str, Any]) -> float:
        raise NotImplementedError


class DeltaComputer(ABC):
    """High-level: alignment output → structured delta result."""

    @abstractmethod
    def compute(
        self,
        alignment: AlignmentResult,
        *,
        base: CanonicalDocument | None = None,
        revised: CanonicalDocument | None = None,
    ) -> Any:
        raise NotImplementedError
