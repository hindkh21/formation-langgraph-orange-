"""Token pricing + cost accounting helpers — ✅ PROVIDED, no changes needed.

Everything downstream (the cost-tracking middleware in `budget.py`, the
benchmark in `main.py`) reads its numbers from here, so there is exactly
one place to adjust when prices move.

⚠️  The per-token prices below are ILLUSTRATIVE ONLY — rough public list
prices at the time of writing, in USD per 1,000,000 tokens. Always confirm
the current numbers with your provider before quoting a real budget:
https://aws.amazon.com/bedrock/pricing/
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import count_tokens_approximately


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1,000,000 tokens."""

    input_per_mtok: float
    output_per_mtok: float


# Keyed by the model id you pass to `init_chat_model` / `create_agent`, and
# by whatever ends up in `AIMessage.response_metadata["model_name"]`.
PRICE_TABLE: dict[str, ModelPrice] = {
    "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0": ModelPrice(input_per_mtok=1.00, output_per_mtok=5.00),
    "bedrock:eu.anthropic.claude-sonnet-4-5-20250929-v1:0": ModelPrice(input_per_mtok=3.00, output_per_mtok=15.00),
}

# Used when a model id isn't in the table — deliberately not free, so an
# unknown model still shows up as a cost in the benchmark.
DEFAULT_PRICE = ModelPrice(input_per_mtok=1.00, output_per_mtok=3.00)


def price_for(model_id: str | None) -> ModelPrice:
    """Look up the price row for a model id, falling back to DEFAULT_PRICE."""
    if not model_id:
        return DEFAULT_PRICE
    return PRICE_TABLE.get(model_id, DEFAULT_PRICE)


def cost_usd(model_id: str | None, input_tokens: int, output_tokens: int) -> float:
    """Cost in USD of one model call, given its token counts."""
    price = price_for(model_id)
    return (
        (input_tokens / 1_000_000) * price.input_per_mtok
        + (output_tokens / 1_000_000) * price.output_per_mtok
    )


def usage_of(message: BaseMessage) -> tuple[int, int]:
    """Best-effort ``(input_tokens, output_tokens)`` for one AI message.

    Real providers attach ``usage_metadata``. When it's missing (some fake
    models in tests, or a streamed chunk that hasn't been aggregated yet)
    we fall back to an approximate count of the message text, so the
    benchmark still produces a number rather than a zero.
    """
    usage = getattr(message, "usage_metadata", None)
    if usage:
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    return 0, count_tokens_approximately([message])


def model_id_of(message: BaseMessage) -> str | None:
    """Pull the model id out of an AI message's ``response_metadata``.

    Providers are not consistent about the key name, hence the two lookups.
    """
    meta = getattr(message, "response_metadata", None) or {}
    return meta.get("model_name") or meta.get("model")
