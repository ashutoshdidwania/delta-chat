"""LLM ports — swappable providers.

Business logic and services must depend on these interfaces only.
Never import vendor SDKs (openai, anthropic, google.genai) outside adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Sequence

from delta_chat.domain.chat import ChatMessage, LLMResponse


class LLMProviderName(str, Enum):
    """Registered provider ids used by the DI factory."""

    OPENAI = "openai"
    CLAUDE = "claude"
    GEMINI = "gemini"


class LLMProvider(ABC):
    """
    Chat/completions provider port.

    OpenAI is the default concrete adapter. Claude and Gemini adapters plug in
    behind the same interface without changing chat/business services.
    """

    @property
    @abstractmethod
    def name(self) -> LLMProviderName:
        """Stable provider identifier for telemetry and config."""

    @property
    @abstractmethod
    def default_model(self) -> str:
        """Model used when ``complete(..., model=None)``."""

    @abstractmethod
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Run a chat completion and return a normalized ``LLMResponse``."""

    def ping(self) -> bool:
        """Optional readiness probe; adapters may override."""
        return True


class EmbeddingProvider(ABC):
    """Text embedding provider used by retrieval indexing."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError

    @property
    @abstractmethod
    def dimensions(self) -> int:
        raise NotImplementedError
