"""LLM-facing application service — depends only on the ``LLMProvider`` port."""

from __future__ import annotations

import logging
from typing import Sequence

from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.ports.llm import LLMProvider

logger = logging.getLogger(__name__)


class CompletionService:
    """
    Thin application service for chat completions.

    Intentionally has no imports of ``openai``, ``anthropic``, or Google SDKs.
    The concrete provider is injected at construction time.
    """

    def __init__(self, llm: LLMProvider, *, logger_: logging.Logger | None = None) -> None:
        self._llm = llm
        self._log = logger_ or logger

    @property
    def provider_name(self) -> str:
        return self._llm.name.value

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self._log.info(
            "completion_service.complete",
            extra={
                "provider": self._llm.name.value,
                "model": model or self._llm.default_model,
                "messages": len(messages),
            },
        )
        return self._llm.complete(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def complete_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> str:
        messages: list[ChatMessage] = []
        if system:
            messages.append(ChatMessage(role="system", content=system))
        messages.append(ChatMessage(role="user", content=prompt))
        return self.complete(messages, model=model).content
