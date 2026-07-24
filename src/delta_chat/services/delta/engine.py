"""Delta engine — alignment output → structured ``Delta`` objects."""

from __future__ import annotations

import logging

from delta_chat.domain.delta import AlignmentResult, Delta, DeltaResult, DeltaSummaryCounts
from delta_chat.domain.document import CanonicalDocument
from delta_chat.domain.enums import ChangeKind
from delta_chat.ports.delta import ChangeClassifier, ConfidenceScorer, DeltaComputer
from delta_chat.services.delta.classifier import (
    AlignmentConfidenceScorer,
    RuleBasedChangeClassifier,
)

logger = logging.getLogger(__name__)

ENGINE_VERSION = "0.1.0"


class DeltaEngine(DeltaComputer):
    """
    Convert ``AlignmentResult`` into a typed, located, confidence-scored
    ``DeltaResult``.

    Pipeline: classify alignments → score confidences → aggregate counts.
    Identical alignments are dropped (not deltas). LLM is not used here.
    """

    def __init__(
        self,
        *,
        classifier: ChangeClassifier | None = None,
        scorer: ConfidenceScorer | None = None,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._classifier = classifier or RuleBasedChangeClassifier(logger_=logger_)
        self._scorer = scorer or AlignmentConfidenceScorer()
        self._log = logger_ or logger

    def compute(
        self,
        alignment: AlignmentResult,
        *,
        base: CanonicalDocument | None = None,
        revised: CanonicalDocument | None = None,
    ) -> DeltaResult:
        self._log.info(
            "delta_engine.start",
            extra={
                "base_pid": alignment.base_pid,
                "revised_pid": alignment.revised_pid,
                "alignments": len(alignment.alignments),
            },
        )

        raw_deltas = self._classifier.classify(
            alignment.alignments,
            base=base,
            revised=revised,
        )
        deltas = [self._apply_confidence(delta) for delta in raw_deltas]
        counts = _count(deltas)

        result = DeltaResult(
            base_pid=alignment.base_pid,
            revised_pid=alignment.revised_pid,
            deltas=deltas,
            counts=counts,
            alignment_stats=dict(alignment.stats or {}),
            engine_version=ENGINE_VERSION,
        )
        self._log.info(
            "delta_engine.done",
            extra={
                "base_pid": alignment.base_pid,
                "revised_pid": alignment.revised_pid,
                "deltas": len(deltas),
                "added": counts.added,
                "removed": counts.removed,
                "modified": counts.modified,
                "moved": counts.moved,
            },
        )
        return result

    def compute_from_documents(
        self,
        base: CanonicalDocument,
        revised: CanonicalDocument,
        *,
        aligner: object | None = None,
    ) -> DeltaResult:
        """Convenience: align then compute (optional aligner injection)."""
        from delta_chat.services.delta.aligner import AlignmentEngine

        engine = aligner if aligner is not None else AlignmentEngine()
        if hasattr(engine, "align"):
            alignment = engine.align(base, revised)  # type: ignore[union-attr]
        else:
            raise TypeError("aligner must provide align(base, revised)")
        return self.compute(alignment, base=base, revised=revised)

    def _apply_confidence(self, delta: Delta) -> Delta:
        evidence = {
            "alignment_confidence": delta.confidence,
            "text_similarity": delta.attributes.get("text_similarity", 0.0),
            "spatial_similarity": delta.attributes.get("spatial_similarity", 0.0),
            "match_kind": delta.attributes.get("match_kind"),
        }
        scored = self._scorer.score(delta, evidence)
        return delta.model_copy(update={"confidence": scored})


def _count(deltas: list[Delta]) -> DeltaSummaryCounts:
    counts = DeltaSummaryCounts()
    for delta in deltas:
        if delta.kind is ChangeKind.ADDED:
            counts.added += 1
        elif delta.kind is ChangeKind.REMOVED:
            counts.removed += 1
        elif delta.kind is ChangeKind.MODIFIED:
            counts.modified += 1
        elif delta.kind is ChangeKind.MOVED:
            counts.moved += 1
    return counts
