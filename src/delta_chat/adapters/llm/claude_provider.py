"""Anthropic Claude adapter seam — interface-ready, implementation deferred."""

from __future__ import annotations

import logging
from typing import Any, Sequence

from delta_chat.adapters.llm.common import require_nonempty_messages
from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.ports.llm import LLMProvider, LLMProviderName

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_MODEL = "claude-3-5-sonnet-latest"


class ClaudeNotImplementedError(NotImplementedError):
    """Raised until the Anthropic SDK integration is completed."""


class ClaudeLLMProvider(LLMProvider):
    """
    Future Claude implementation behind the shared ``LLMProvider`` port.

    Registering this adapter in the DI container requires no changes to chat
    services — only swap ``llm_provider=claude`` in settings.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_CLAUDE_MODEL,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._log = logger_ or logger

    @property
    def name(self) -> LLMProviderName:
        return LLMProviderName.CLAUDE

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
            "claude.complete.not_implemented",
            extra={"model": model or self._model},
        )
        raise ClaudeNotImplementedError(
            "ClaudeLLMProvider is a reserved seam. Implement Anthropic Messages API "
            "here (import anthropic only inside this module), then register via "
            "create_llm_provider(LLMProviderName.CLAUDE)."
        )

    def ping(self) -> bool:
        return False
