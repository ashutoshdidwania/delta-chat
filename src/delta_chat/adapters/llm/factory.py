"""LLM provider factory — composition-root helper for dependency injection."""

from __future__ import annotations

import logging
from typing import Any

from delta_chat.adapters.llm.claude_provider import ClaudeLLMProvider
from delta_chat.adapters.llm.gemini_provider import GeminiLLMProvider
from delta_chat.adapters.llm.openai_provider import OpenAILLMProvider
from delta_chat.ports.llm import LLMProvider, LLMProviderName

logger = logging.getLogger(__name__)


def create_llm_provider(
    provider: LLMProviderName | str = LLMProviderName.OPENAI,
    *,
    model: str | None = None,
    api_key: str | None = None,
    **kwargs: Any,
) -> LLMProvider:
    """
    Build an ``LLMProvider`` by name.

    Services should receive the returned instance via DI — they must not call
    this factory on every request if a singleton is preferred; the container owns lifetime.
    """
    name = LLMProviderName(provider) if not isinstance(provider, LLMProviderName) else provider
    log = kwargs.pop("logger_", None) or logger

    if name is LLMProviderName.OPENAI:
        init_kwargs: dict[str, Any] = {"api_key": api_key, "logger_": log, **kwargs}
        if model is not None:
            init_kwargs["model"] = model
        return OpenAILLMProvider(**init_kwargs)

    if name is LLMProviderName.CLAUDE:
        init_kwargs = {"api_key": api_key, "logger_": log, **kwargs}
        if model is not None:
            init_kwargs["model"] = model
        return ClaudeLLMProvider(**init_kwargs)

    if name is LLMProviderName.GEMINI:
        init_kwargs = {"api_key": api_key, "logger_": log, **kwargs}
        if model is not None:
            init_kwargs["model"] = model
        return GeminiLLMProvider(**init_kwargs)

    raise ValueError(f"Unknown LLM provider: {name!r}")
