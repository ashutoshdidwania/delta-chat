"""Unit tests for LLM provider abstraction + DI (no live API calls)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Sequence

import pytest

from delta_chat.adapters.llm import (
    ClaudeLLMProvider,
    ClaudeNotImplementedError,
    GeminiLLMProvider,
    GeminiNotImplementedError,
    OpenAILLMProvider,
    OpenAIProviderError,
    create_llm_provider,
)
from delta_chat.adapters.llm.common import estimate_openai_cost_usd
from delta_chat.config import Settings, build_container
from delta_chat.domain.chat import ChatMessage, LLMResponse
from delta_chat.ports.llm import LLMProvider, LLMProviderName
from delta_chat.services.chat import CompletionService


class _FakeChoiceMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeChoiceMessage(content)
        self.finish_reason = "stop"


class _FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            id="chatcmpl-test",
            model=kwargs.get("model", "gpt-4o-mini"),
            choices=[_FakeChoice("grounded answer")],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8, total_tokens=20),
        )


class _FakeChat:
    def __init__(self) -> None:
        self.completions = _FakeCompletions()


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.chat = _FakeChat()


class RecordingProvider(LLMProvider):
    """Stand-in provider to prove business logic only uses the port."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self) -> LLMProviderName:
        return LLMProviderName.OPENAI

    @property
    def default_model(self) -> str:
        return "fake-model"

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(content="ok", model=model or self.default_model, total_tokens=1)


def test_openai_provider_uses_injected_client_not_sdk_import_path() -> None:
    client = _FakeOpenAIClient()
    provider = OpenAILLMProvider(api_key="sk-test", client=client, model="gpt-4o-mini")
    result = provider.complete(
        [ChatMessage(role="user", content="What changed?")],
        temperature=0.0,
        max_tokens=64,
    )
    assert isinstance(result, LLMResponse)
    assert result.content == "grounded answer"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 8
    assert result.total_tokens == 20
    assert result.estimated_cost_usd is not None
    assert result.raw["provider"] == "openai"
    assert client.chat.completions.calls[0]["model"] == "gpt-4o-mini"
    assert client.chat.completions.calls[0]["messages"][0]["role"] == "user"


def test_openai_requires_api_key_without_client() -> None:
    provider = OpenAILLMProvider(api_key=None, client=None)
    with pytest.raises(OpenAIProviderError, match="OPENAI_API_KEY"):
        provider.complete([ChatMessage(role="user", content="hi")])


def test_claude_and_gemini_seams_raise_not_implemented() -> None:
    with pytest.raises(ClaudeNotImplementedError):
        ClaudeLLMProvider().complete([ChatMessage(role="user", content="hi")])
    with pytest.raises(GeminiNotImplementedError):
        GeminiLLMProvider().complete([ChatMessage(role="user", content="hi")])


def test_factory_builds_each_provider_type() -> None:
    openai = create_llm_provider(LLMProviderName.OPENAI, api_key="sk-x", client=_FakeOpenAIClient())
    assert openai.name is LLMProviderName.OPENAI
    assert create_llm_provider("claude").name is LLMProviderName.CLAUDE
    assert create_llm_provider("gemini").name is LLMProviderName.GEMINI


def test_completion_service_depends_only_on_port() -> None:
    provider = RecordingProvider()
    service = CompletionService(provider)
    text = service.complete_text("hello", system="You are helpful.")
    assert text == "ok"
    assert provider.calls == 1
    assert service.provider_name == "openai"


def test_container_di_wires_openai_from_settings() -> None:
    settings = Settings(
        llm_provider=LLMProviderName.OPENAI,
        llm_model="gpt-4o-mini",
        openai_api_key="sk-from-settings",
    )
    container = build_container(settings)
    from delta_chat.adapters.observability.llm_telemetry import TelemetryLLMProvider

    assert isinstance(container.llm, TelemetryLLMProvider)
    assert isinstance(container.llm.inner, OpenAILLMProvider)
    assert container.llm.default_model == "gpt-4o-mini"
    # Business service resolved via injected port
    service = CompletionService(container.llm)
    assert service.provider_name == "openai"


def test_container_can_select_claude_seam() -> None:
    settings = Settings(llm_provider=LLMProviderName.CLAUDE, anthropic_api_key="ak-test")
    container = build_container(settings)
    from delta_chat.adapters.observability.llm_telemetry import TelemetryLLMProvider

    assert isinstance(container.llm, TelemetryLLMProvider)
    assert isinstance(container.llm.inner, ClaudeLLMProvider)


def test_estimate_openai_cost() -> None:
    cost = estimate_openai_cost_usd("gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=0)
    assert cost == pytest.approx(0.15)


def test_business_modules_do_not_import_openai_sdk() -> None:
    """Guardrail: services/config must not import the OpenAI SDK directly."""
    import delta_chat.services.chat.completion as completion_mod
    import delta_chat.config.container as container_mod

    assert not hasattr(completion_mod, "openai")
    assert "openai" not in dir(completion_mod)
    src = completion_mod.__file__
    assert src is not None
    text = open(src, encoding="utf-8").read()
    assert "import openai" not in text
    assert "from openai" not in text

    container_src = open(container_mod.__file__, encoding="utf-8").read()
    assert "import openai" not in container_src
    assert "from openai" not in container_src
