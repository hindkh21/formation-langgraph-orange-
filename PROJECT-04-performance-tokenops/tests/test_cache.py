"""Tests for lever 1 — the response cache (src/nova_tokenops/cache.py).

Run with: `pytest tests/test_cache.py -v`

No API key, no network. A `CountingModel` (see conftest.py) stands in for
the real model; the key assertion is that on a repeated prompt it is
*not* called a second time.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage

from nova_tokenops.cache import ResponseCacheMiddleware

from .conftest import CountingModel


def _agent(model, cache):
    return create_agent(model=model, tools=[], middleware=[cache])


class TestCacheKey:
    """The provided key function — should pass before wrap_model_call is done."""

    def test_same_content_same_key(self):
        a = [HumanMessage(content="hello", id="run-1")]
        b = [HumanMessage(content="hello", id="run-2")]
        assert ResponseCacheMiddleware.cache_key(a) == ResponseCacheMiddleware.cache_key(b)

    def test_different_content_different_key(self):
        a = [HumanMessage(content="hello")]
        b = [HumanMessage(content="goodbye")]
        assert ResponseCacheMiddleware.cache_key(a) != ResponseCacheMiddleware.cache_key(b)


class TestCacheWiring:
    def test_is_agent_middleware(self):
        assert isinstance(ResponseCacheMiddleware(), AgentMiddleware)


class TestCacheBehaviour:
    def test_repeated_prompt_does_not_call_model_again(self):
        model = CountingModel(reply="cached answer")
        cache = ResponseCacheMiddleware()
        agent = _agent(model, cache)

        first = agent.invoke({"messages": [HumanMessage(content="what are your hours?")]})
        second = agent.invoke({"messages": [HumanMessage(content="what are your hours?")]})

        assert model.call_count == 1
        assert cache.misses == 1
        assert cache.hits == 1
        # Same answer served both times.
        assert first["messages"][-1].content == second["messages"][-1].content == "cached answer"

    def test_distinct_prompts_are_both_computed(self):
        model = CountingModel()
        cache = ResponseCacheMiddleware()
        agent = _agent(model, cache)

        agent.invoke({"messages": [HumanMessage(content="question one")]})
        agent.invoke({"messages": [HumanMessage(content="question two")]})

        assert model.call_count == 2
        assert cache.hits == 0
        assert cache.misses == 2

    def test_hit_rate_reported(self):
        model = CountingModel()
        cache = ResponseCacheMiddleware()
        agent = _agent(model, cache)

        for _ in range(4):
            agent.invoke({"messages": [HumanMessage(content="same thing")]})

        # 1 miss + 3 hits.
        assert cache.hit_rate == 0.75

    def test_cache_hit_is_marked_free_for_cost_tracking(self):
        from nova_tokenops.budget import price_message

        model = CountingModel()
        cache = ResponseCacheMiddleware()
        agent = _agent(model, cache)

        agent.invoke({"messages": [HumanMessage(content="hello")]})
        served = agent.invoke({"messages": [HumanMessage(content="hello")]})

        # The re-served message must price to $0 (it was paid for on the miss).
        assert price_message(served["messages"][-1]) == 0.0
