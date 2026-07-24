"""Sentence-Transformers embedding provider (swappable via EmbeddingProvider port)."""

from __future__ import annotations

import logging
from functools import cached_property
from typing import Sequence

from delta_chat.ports.llm import EmbeddingProvider

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """
    Local embedding model via ``sentence-transformers``.

    Lazy-loads the model on first embed call so importing the module is cheap.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str | None = None,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._log = logger_ or logger
        self._dims: int | None = None

    @cached_property
    def _model(self):  # noqa: ANN202 — sentence_transformers type is heavy
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install with: pip install 'delta-chat[retrieval]'"
            ) from exc
        self._log.info(
            "sentence_transformers.load",
            extra={"model": self._model_name, "device": self._device},
        )
        return SentenceTransformer(self._model_name, device=self._device)

    @property
    def dimensions(self) -> int:
        if self._dims is None:
            vec = self.embed(["dimension probe"])[0]
            self._dims = len(vec)
        return self._dims

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        out = [row.astype(float).tolist() for row in vectors]
        if self._dims is None and out:
            self._dims = len(out[0])
        self._log.debug(
            "sentence_transformers.embed",
            extra={"texts": len(texts), "dims": self._dims},
        )
        return out


# Re-export for backward-compatible imports from this module.
from delta_chat.adapters.embeddings.hashing import HashingEmbeddingProvider  # noqa: E402

__all__ = [
    "DEFAULT_MODEL",
    "HashingEmbeddingProvider",
    "SentenceTransformerEmbeddingProvider",
]
