"""Shared LLM adapter helpers (cost estimates, message mapping)."""

from __future__ import annotations

from typing import Any, Sequence

from delta_chat.domain.chat import ChatMessage

# Approximate USD per 1M tokens (input, output). Used for telemetry only.
_OPENAI_PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-3.5-turbo": (0.50, 1.50),
}


def messages_to_dicts(messages: Sequence[ChatMessage]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages]


def estimate_openai_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    prices = _OPENAI_PRICE_PER_1M.get(model)
    if prices is None:
        # Prefix match e.g. gpt-4o-mini-2024-07-18
        for key, value in _OPENAI_PRICE_PER_1M.items():
            if model.startswith(key):
                prices = value
                break
    if prices is None:
        return None
    inp, out = prices
    return round((prompt_tokens * inp + completion_tokens * out) / 1_000_000, 8)


def require_nonempty_messages(messages: Sequence[ChatMessage]) -> None:
    if not messages:
        raise ValueError("messages must not be empty")
    for msg in messages:
        if msg.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"unsupported chat role: {msg.role!r}")


def merge_extra(base: dict[str, Any] | None, extra: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(base or {})
    if extra:
        out.update(extra)
    return out
