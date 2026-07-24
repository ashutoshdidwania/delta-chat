"""Layout analyzers — LayoutParser when available, heuristic fallback otherwise."""

from __future__ import annotations

import io
import logging
from typing import Any

from delta_chat.adapters.ocr.availability import layoutparser_available
from delta_chat.adapters.ocr.retry import with_retries
from delta_chat.domain.geometry import BBox, CoordinateUnit
from delta_chat.domain.ocr import OCRToken
from delta_chat.ports.layout import LayoutAnalyzer, LayoutBlock, LayoutBlockType

logger = logging.getLogger(__name__)

# Map common LayoutParser / PubLayNet labels → our enum.
_LABEL_MAP: dict[str, LayoutBlockType] = {
    "title": LayoutBlockType.TITLE,
    "text": LayoutBlockType.TEXT,
    "list": LayoutBlockType.LIST,
    "table": LayoutBlockType.TABLE,
    "figure": LayoutBlockType.FIGURE,
    "header": LayoutBlockType.HEADER,
    "footer": LayoutBlockType.FOOTER,
}


class LayoutParserAnalyzer(LayoutAnalyzer):
    """
    LayoutParser-backed detector.

    Uses ``lpDetectron2LayoutModel`` / PubLayNet when models are installed.
    Falls back to raising if layoutparser cannot construct a model — callers
    should use ``build_layout_analyzer()`` which prefers this then heuristic.
    """

    def __init__(
        self,
        *,
        model: Any | None = None,
        score_threshold: float = 0.5,
        max_attempts: int = 2,
        logger_: logging.Logger | None = None,
    ) -> None:
        if not layoutparser_available() and model is None:
            raise RuntimeError("layoutparser is not installed")
        self._model = model
        self._score_threshold = score_threshold
        self._max_attempts = max_attempts
        self._log = logger_ or logger
        self._model_loaded = model is not None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        import layoutparser as lp

        # PubLayNet Detectron2 model — may download weights on first use.
        self._model = lp.Detectron2LayoutModel(
            config_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
            label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
            extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", self._score_threshold],
        )
        self._model_loaded = True
        return self._model

    def analyze(self, image_bytes: bytes, *, page_number: int) -> list[LayoutBlock]:
        def _run() -> list[LayoutBlock]:
            return self._analyze_once(image_bytes, page_number=page_number)

        return with_retries(
            "layoutparser.analyze",
            _run,
            max_attempts=self._max_attempts,
            base_delay_seconds=0.3,
            log=self._log,
        )

    def _analyze_once(self, image_bytes: bytes, *, page_number: int) -> list[LayoutBlock]:
        import layoutparser as lp
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        model = self._ensure_model()
        layout = model.detect(image)
        blocks: list[LayoutBlock] = []
        for idx, element in enumerate(layout):
            score = float(getattr(element, "score", 1.0) or 1.0)
            if score < self._score_threshold:
                continue
            x0, y0, x1, y1 = (float(v) for v in element.coordinates)
            if x1 < x0:
                x0, x1 = x1, x0
            if y1 < y0:
                y0, y1 = y1, y0
            label = str(getattr(element, "type", "text") or "text").lower()
            block_type = _LABEL_MAP.get(label, LayoutBlockType.TEXT)
            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_number}-lp{idx}",
                    block_type=block_type,
                    bbox=BBox(
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        unit=CoordinateUnit.PIXEL,
                        confidence=score,
                    ),
                    confidence=score,
                )
            )
        self._log.info(
            "layoutparser.analyze.done",
            extra={"page": page_number, "blocks": len(blocks)},
        )
        return blocks


class HeuristicLayoutAnalyzer(LayoutAnalyzer):
    """
    Lightweight layout without LayoutParser.

    Clusters OCR tokens into line/paragraph regions by vertical proximity.
    Used when LayoutParser is unavailable or fails after retries.
    """

    def __init__(
        self,
        *,
        line_y_tolerance: float = 12.0,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._line_y_tol = line_y_tolerance
        self._log = logger_ or logger
        self._pending_tokens: list[OCRToken] = []

    def set_tokens(self, tokens: list[OCRToken]) -> None:
        """Optional: seed analyzer with OCR tokens for clustering."""
        self._pending_tokens = list(tokens)

    def analyze_tokens(self, tokens: list[OCRToken], *, page_number: int) -> list[LayoutBlock]:
        """Cluster OCR tokens into layout blocks without requiring an image."""
        return self._cluster_tokens(tokens, page_number=page_number)

    def analyze(self, image_bytes: bytes, *, page_number: int) -> list[LayoutBlock]:
        # If we have tokens, cluster them; else return a single full-page block.
        if self._pending_tokens:
            blocks = self._cluster_tokens(self._pending_tokens, page_number=page_number)
            self._pending_tokens = []
            return blocks

        if not image_bytes:
            return []

        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes))
        w, h = image.size
        self._log.info(
            "heuristic_layout.full_page",
            extra={"page": page_number, "width": w, "height": h},
        )
        return [
            LayoutBlock(
                block_id=f"p{page_number}-h0",
                block_type=LayoutBlockType.TEXT,
                bbox=BBox(
                    x0=0,
                    y0=0,
                    x1=float(w),
                    y1=float(h),
                    unit=CoordinateUnit.PIXEL,
                    confidence=0.5,
                ),
                confidence=0.5,
            )
        ]

    def _cluster_tokens(self, tokens: list[OCRToken], *, page_number: int) -> list[LayoutBlock]:
        ordered = sorted(tokens, key=lambda t: (t.bbox.y0, t.bbox.x0))
        if not ordered:
            return []

        lines: list[list[OCRToken]] = [[ordered[0]]]
        for token in ordered[1:]:
            anchor = lines[-1][0]
            if abs(token.bbox.y0 - anchor.bbox.y0) <= self._line_y_tol:
                lines[-1].append(token)
            else:
                lines.append([token])

        blocks: list[LayoutBlock] = []
        for idx, line in enumerate(lines):
            x0 = min(t.bbox.x0 for t in line)
            y0 = min(t.bbox.y0 for t in line)
            x1 = max(t.bbox.x1 for t in line)
            y1 = max(t.bbox.y1 for t in line)
            conf = sum(t.confidence for t in line) / len(line)
            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_number}-h{idx}",
                    block_type=LayoutBlockType.TEXT,
                    bbox=BBox(
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        unit=CoordinateUnit.PIXEL,
                        confidence=conf,
                    ),
                    confidence=conf,
                )
            )
        self._log.info(
            "heuristic_layout.clustered",
            extra={"page": page_number, "blocks": len(blocks)},
        )
        return blocks


class ResilientLayoutAnalyzer(LayoutAnalyzer):
    """Try LayoutParser; on failure / unavailability, use heuristic (+ OCR tokens)."""

    def __init__(
        self,
        primary: LayoutAnalyzer | None,
        fallback: HeuristicLayoutAnalyzer,
        *,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._log = logger_ or logger

    def analyze(self, image_bytes: bytes, *, page_number: int) -> list[LayoutBlock]:
        if self._primary is not None:
            try:
                blocks = self._primary.analyze(image_bytes, page_number=page_number)
                if blocks:
                    return blocks
                self._log.warning(
                    "layout.primary_empty",
                    extra={"page": page_number},
                )
            except Exception as exc:  # noqa: BLE001
                self._log.warning(
                    "layout.primary_failed",
                    extra={"page": page_number, "error": str(exc)},
                )
        return self._fallback.analyze(image_bytes, page_number=page_number)


def build_layout_analyzer(
    *,
    prefer_layoutparser: bool = True,
    injected_model: Any | None = None,
    logger_: logging.Logger | None = None,
) -> LayoutAnalyzer:
    log = logger_ or logger
    heuristic = HeuristicLayoutAnalyzer(logger_=log)
    primary: LayoutAnalyzer | None = None
    if injected_model is not None:
        primary = LayoutParserAnalyzer(model=injected_model, logger_=log)
    elif prefer_layoutparser and layoutparser_available():
        try:
            primary = LayoutParserAnalyzer(logger_=log)
        except Exception as exc:  # noqa: BLE001
            log.warning("layoutparser.init_failed", extra={"error": str(exc)})
            primary = None
    return ResilientLayoutAnalyzer(primary, heuristic, logger_=log)
