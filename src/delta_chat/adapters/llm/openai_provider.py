"""OpenAI chat completions adapter — the only module that imports the OpenAI SDK."""

from __future__ import annotations

import logging
import os
from typing import Any, Sequence

from delta_chat.adapters.llm.common import (
    estimate_openai_cost_usd,
    merge_extra,
    messages_to_dicts,
    require_nonempty_messages,
)
from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.domain.errors import LLMError
from delta_chat.ports.llm import LLMProvider, LLMProviderName

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


class OpenAIProviderError(LLMError):
    """Raised when the OpenAI SDK call fails or is misconfigured."""


class OpenAILLMProvider(LLMProvider):
    """
    Production OpenAI implementation of ``LLMProvider``.

    Credentials are read from the constructor / environment — never hardcoded.
    Callers receive ``LLMResponse`` only; they never see the OpenAI client.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_OPENAI_MODEL,
        base_url: str | None = None,
        organization: str | None = None,
        timeout_seconds: float = 60.0,
        default_temperature: float = 0.2,
        default_max_tokens: int | None = 1024,
        client: Any | None = None,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._model = model
        self._base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self._organization = organization or os.getenv("OPENAI_ORG_ID")
        self._timeout = timeout_seconds
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._log = logger_ or logger
        self._client = client

    @property
    def name(self) -> LLMProviderName:
        return LLMProviderName.OPENAI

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
        client = self._get_client()
        resolved_model = model or self._model
        resolved_temp = self._default_temperature if temperature is None else temperature
        resolved_max = self._default_max_tokens if max_tokens is None else max_tokens

        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages_to_dicts(messages),
            "temperature": resolved_temp,
        }
        if resolved_max is not None:
            kwargs["max_tokens"] = resolved_max
        kwargs = merge_extra(kwargs, extra)

        self._log.info(
            "openai.complete.start",
            extra={
                "provider": self.name.value,
                "model": resolved_model,
                "messages": len(messages),
            },
        )
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 — normalize vendor errors
            self._log.exception("openai.complete.failed", extra={"model": resolved_model})
            raise OpenAIProviderError(f"OpenAI completion failed: {exc}") from exc

        choice = response.choices[0]
        content = (choice.message.content or "").strip()
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)
        cost = estimate_openai_cost_usd(resolved_model, prompt_tokens, completion_tokens)

        result = LLMResponse(
            content=content,
            model=getattr(response, "model", None) or resolved_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            raw={
                "id": getattr(response, "id", None),
                "provider": self.name.value,
                "finish_reason": getattr(choice, "finish_reason", None),
            },
        )
        self._log.info(
            "openai.complete.done",
            extra={
                "model": result.model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "estimated_cost_usd": cost,
            },
        )
        return result

    def ping(self) -> bool:
        try:
            self._get_client()
            return bool(self._api_key)
        except OpenAIProviderError:
            return False

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise OpenAIProviderError(
                "OPENAI_API_KEY is not set. Pass api_key=... or export OPENAI_API_KEY."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise OpenAIProviderError(
                "openai package is not installed. Install with: pip install 'delta-chat[llm]'"
            ) from exc

        kwargs: dict[str, Any] = {"api_key": self._api_key, "timeout": self._timeout}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        if self._organization:
            kwargs["organization"] = self._organization
        self._client = OpenAI(**kwargs)
        return self._client
