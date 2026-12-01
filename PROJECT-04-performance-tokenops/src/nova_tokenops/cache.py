"""Lever 1/4 — a response cache at the model-call boundary.

Why a custom middleware and not LangChain's global ``set_llm_cache``?
``set_llm_cache`` keys on the *fully serialized* request, message IDs
included, and ``create_agent`` mints fresh message IDs on every run — so
with an agent the global cache almost never hits
(langchain-ai/langchain#31949). Keying on ``(role, content)`` pairs
ourselves, and ignoring the volatile fields, fixes that.

This is deliberately an *exact-match* cache: same conversation prefix ->
same cached answer. Semantic caching (embed the request, reuse a
"close enough" answer) is a nice-to-have in the brief, not the baseline —
get exact-match solid first.
"""

from __future__ import annotations

import hashlib
import json

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import BaseMessage

CACHE_HIT_MARKER = "nova_cache"


def mark_cache_hit(response: object) -> object:
    """Tag a re-served response so ``budget.price_message`` values it at $0.

    ✅ PROVIDED. Mutates the last message's ``response_metadata`` in place
    and returns the same response object for convenient chaining.
    """
    try:
        message = response.result[-1]  # type: ignore[attr-defined]
        message.response_metadata = {**(message.response_metadata or {}), CACHE_HIT_MARKER: "hit"}
    except (AttributeError, IndexError):
        pass
    return response


class ResponseCacheMiddleware(AgentMiddleware):
    """Short-circuits the model call when this exact conversation prefix has
    been seen before.

    Wraps the model call via ``wrap_model_call``: on a cache hit it returns
    the stored response and the handler is never invoked — no request
    leaves the process, no tokens are billed. ``hits`` / ``misses`` are
    kept so the benchmark can report a hit rate.
    """

    def __init__(self) -> None:
        super().__init__()
        # Maps a conversation-prefix hash -> the ModelResponse produced for
        # it. A ModelResponse is a small dataclass of messages; caching and
        # re-returning the object is fine.
        self._store: dict[str, object] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def cache_key(messages: list[BaseMessage]) -> str:
        """Stable key from the *content* of the conversation so far.

        ✅ PROVIDED — this is the part that makes the cache actually hit
        with an agent: only ``(type, content)`` goes into the hash, so
        volatile fields like ``id`` don't bust it. No changes needed here.
        """
        payload = json.dumps(
            [(m.type, m.content) for m in messages],
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def wrap_model_call(self, request, handler):
        """Check the cache; call the model only on a miss.

        Args:
            request: The upcoming model call, as a `ModelRequest`. Full
                field list (from `langchain.agents.middleware.types`):
                `model` (`BaseChatModel`), `messages` (`list[AnyMessage]`,
                system message excluded), `system_message`, `tools`,
                `tool_choice`, `response_format`, `state`, `runtime`,
                `model_settings`. This middleware only needs `.messages` —
                see `router.py`'s `wrap_model_call` for one that also swaps
                `.model` via `request.override(...)`. Never assign to a
                field directly (`request.model = ...`): `ModelRequest` is
                meant to be read, or replaced wholesale with `.override()`.
            handler: A callable, `handler(request) -> ModelResponse`.
                Calling it is what actually runs the model — skip the call
                (as below, on a cache HIT) to short-circuit for free, or
                call it and inspect/transform what comes back.

        Returns:
            A `ModelResponse` — the one field you touch here is `.result`
            (`list[BaseMessage]`, normally one `AIMessage`). `mark_cache_hit`
            already builds one for the HIT path; on a MISS, whatever
            `handler(request)` returns already satisfies this, so just
            store and return it unchanged.

        # TODO:
        # 1. key = self.cache_key(request.messages)
        # 2. If key is in self._store:                     # cache HIT
        #       - self.hits += 1
        #       - return mark_cache_hit(self._store[key])  # handler NOT called
        # 3. Otherwise:                                     # cache MISS
        #       - self.misses += 1
        #       - response = handler(request)
        #       - self._store[key] = response
        #       - return response
        #
        # Step 2 uses mark_cache_hit (provided below) so the cost-tracking
        # middleware prices a re-served answer at $0 — a cache hit really is
        # free, and the benchmark should say so.
        """
                # 1. Key built from the (type, content) of each message, ignoring volatile ids.
        key = self.cache_key(request.messages)

        # 2. Cache HIT: re-serve the stored response, the model is NOT called.
        if key in self._store:
            self.hits += 1
            return mark_cache_hit(self._store[key])

        # 3. Cache MISS: call the model, store its response, return it unchanged.
        self.misses += 1
        response = handler(request)
        self._store[key] = response
        return response

    @property
    def hit_rate(self) -> float:
        """Fraction of model calls served from cache (0.0 when nothing seen)."""
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
