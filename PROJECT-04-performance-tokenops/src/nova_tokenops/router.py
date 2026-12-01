"""Lever 2/4 — dynamic model routing.

Most production traffic is easy: greetings, status lookups, one-line
factual questions. A handful of requests genuinely need a big model:
multi-step reasoning, comparisons, "explain why". Sending *everything* to
the large model is the single biggest line on the bill.

``ModelRouterMiddleware`` classifies each incoming turn with a cheap,
deterministic heuristic and swaps the model for that call via
``request.override(model=...)``. The classifier MUST stay cheap — if you
find yourself wanting an LLM call to decide which LLM to call, you've lost
the savings. (An LLM-based router is a documented nice-to-have; the
regex/length heuristic is the baseline.)
"""

from __future__ import annotations

import re

from langchain.agents.middleware import AgentMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

SMALL_MODEL = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"
LARGE_MODEL = "bedrock:eu.anthropic.claude-sonnet-4-5-20250929-v1:0"

# Phrasings that reliably signal "this needs the big model". Case-insensitive.
COMPLEX_HINTS: list[re.Pattern[str]] = [
    re.compile(r"\bwhy\b", re.IGNORECASE),
    re.compile(r"\bcompare\b", re.IGNORECASE),
    re.compile(r"\banalys[ei]", re.IGNORECASE),
    re.compile(r"\bexplain\b", re.IGNORECASE),
    re.compile(r"step[- ]by[- ]step", re.IGNORECASE),
    re.compile(r"\bpros and cons\b", re.IGNORECASE),
    re.compile(r"\btrade[- ]?offs?\b", re.IGNORECASE),
    re.compile(r"```"),  # a fenced code block in the prompt
]


def estimate_complexity(text: str, *, long_threshold: int = 280) -> str:
    """Return ``"complex"`` or ``"simple"`` for one user message.

    ✅ PROVIDED — tune the threshold/hints if you like, but keep it pure
    string work. Rules, first match wins:
      * long message (>= ``long_threshold`` chars)      -> complex
      * matches any COMPLEX_HINTS pattern                -> complex
      * asks two or more questions ('?' count >= 2)      -> complex
      * otherwise                                        -> simple
    """
    if len(text) >= long_threshold:
        return "complex"
    if any(pattern.search(text) for pattern in COMPLEX_HINTS):
        return "complex"
    if text.count("?") >= 2:
        return "complex"
    return "simple"


def latest_human_text(messages: list[BaseMessage]) -> str:
    """Content of the most recent human message, or ``""``. ✅ PROVIDED."""
    for message in reversed(messages):
        if message.type == "human":
            return message.content if isinstance(message.content, str) else str(message.content)
    return ""


class ModelRouterMiddleware(AgentMiddleware):
    """Routes each model call to the small or the large model based on
    ``estimate_complexity`` of the latest human message.

    ``route_counts`` tracks how many calls went each way, for the benchmark.
    """

    def __init__(
        self,
        small_model: str | BaseChatModel = SMALL_MODEL,
        large_model: str | BaseChatModel = LARGE_MODEL,
    ) -> None:
        super().__init__()
        self.small_model = (
            init_chat_model(small_model) if isinstance(small_model, str) else small_model
        )
        self.large_model = (
            init_chat_model(large_model) if isinstance(large_model, str) else large_model
        )
        self.route_counts: dict[str, int] = {"simple": 0, "complex": 0}

    def wrap_model_call(self, request, handler):
        """Pick a model for this call and delegate to the handler.

        Args:
            request: The upcoming model call, as a `ModelRequest` (see
                `cache.py`'s `wrap_model_call` for the full field list).
                Here you read `.messages` AND build a *new* request with a
                different `.model` via `request.override(model=...)` —
                `.override()` returns a fresh `ModelRequest` with just that
                field swapped; it never mutates the one you were given, and
                the original `request` stays usable/unchanged after the call.
            handler: `handler(some_request) -> ModelResponse`. Pass it the
                *overridden* request, not the original, so your routing
                decision actually takes effect: `handler(request.override(...))`.

        Returns:
            Whatever `handler(...)` returns — a `ModelResponse`. This
            middleware doesn't need to inspect or change it, just forward it.

        # TODO:
        # 1. text = latest_human_text(request.messages)
        # 2. complexity = estimate_complexity(text)
        # 3. self.route_counts[complexity] += 1
        # 4. chosen = self.large_model if complexity == "complex"
        #             else self.small_model
        # 5. return handler(request.override(model=chosen))
        #
        # Note: request.override(...) returns a NEW request; the original is
        # left untouched. Don't mutate request.model directly.
        """
                # 1-2. Classify the latest user message with the cheap heuristic.
        text = latest_human_text(request.messages)
        complexity = estimate_complexity(text)

        # 3. Count the route, for the benchmark.
        self.route_counts[complexity] += 1

        # 4. Pick the model for this call.
        chosen = self.large_model if complexity == "complex" else self.small_model

        # 5. Run the model call with a NEW request where only the model is swapped.
        return handler(request.override(model=chosen))
