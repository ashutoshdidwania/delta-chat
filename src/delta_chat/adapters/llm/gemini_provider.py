"""Google Gemini adapter seam — interface-ready, implementation deferred."""

from __future__ import annotations

import logging
from typing import Any, Sequence

from delta_chat.adapters.llm.common import require_nonempty_messages
from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.ports.llm import LLMProvider, LLMProviderName

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"


class GeminiNotImplementedError(NotImplementedError):
    """Raised until the Google GenAI SDK integration is completed."""


class GeminiLLMProvider(LLMProvider):
    """
    Future Gemini implementation behind the shared ``LLMProvider`` port.

    Business logic stays unchanged when this adapter is completed — only the
    composition root / settings select ``llm_provider=gemini``.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._log = logger_ or logger

    @property
    def name(self) -> LLMProviderName:
        return LLMProviderName.GEMINI

    @property
    def default_model(self) -> str:
        return self._model

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        require_nonempty_messages(messages)
        self._log.warning(
            "gemini.complete.not_implemented",
            extra={"model": model or self._model},
        )
        raise GeminiNotImplementedError(
            "GeminiLLMProvider is a reserved seam. Implement Google GenAI "
            "generateContent here (import google SDKs only inside this module), "
            "then register via create_llm_provider(LLMProviderName.GEMINI)."
        )

    def ping(self) -> bool:
        return False
