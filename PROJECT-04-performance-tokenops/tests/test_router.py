"""Tests for lever 2 — dynamic model routing (src/nova_tokenops/router.py).

Run with: `pytest tests/test_router.py -v`

No API key: the "small" and "large" models are two `CountingModel`
instances, so "which model handled this call" is just a call count.
"""

from __future__ import annotations

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage

from nova_tokenops.router import ModelRouterMiddleware, estimate_complexity

from .conftest import CountingModel


class TestEstimateComplexity:
    """Provided heuristic — these should pass immediately."""

    @pytest.mark.parametrize(
        "text",
        [
            "hi",
            "What are your support hours?",
            "Do you ship to Canada?",
            "Reset my password please",
        ],
    )
    def test_simple(self, text):
        assert estimate_complexity(text) == "simple"

    @pytest.mark.parametrize(
        "text",
        [
            "Why is my order stuck in processing?",
            "Compare the Standard and Premium plans for me.",
            "Please explain step by step how returns work.",
            "What are the trade-offs here?",
            "Is it late? Should I cancel? What are my options?",
            "x" * 300,
        ],
    )
    def test_complex(self, text):
        assert estimate_complexity(text) == "complex"


class TestRouterWiring:
    def test_is_agent_middleware(self):
        mw = ModelRouterMiddleware(CountingModel(), CountingModel())
        assert isinstance(mw, AgentMiddleware)


class TestRouterBehaviour:
    def _agents(self):
        small = CountingModel(reply="small-model-answer", model_name="bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0")
        large = CountingModel(reply="large-model-answer", model_name="bedrock:eu.anthropic.claude-sonnet-4-5-20250929-v1:0")
        router = ModelRouterMiddleware(small_model=small, large_model=large)
        agent = create_agent(model=small, tools=[], middleware=[router])
        return agent, router, small, large

    def test_simple_query_uses_small_model(self):
        agent, router, small, large = self._agents()
        agent.invoke({"messages": [HumanMessage(content="what are your hours?")]})
        assert small.call_count == 1
        assert large.call_count == 0
        assert router.route_counts == {"simple": 1, "complex": 0}

    def test_complex_query_uses_large_model(self):
        agent, router, small, large = self._agents()
        agent.invoke(
            {"messages": [HumanMessage(content="Why is my order delayed and what are my options?")]}
        )
        assert large.call_count == 1
        assert small.call_count == 0
        assert router.route_counts == {"simple": 0, "complex": 1}

    def test_mixed_traffic_splits(self):
        agent, router, small, large = self._agents()
        for q in ["hi", "do you ship to Canada?", "Why did this happen? Explain please."]:
            agent.invoke({"messages": [HumanMessage(content=q)]})
        assert router.route_counts == {"simple": 2, "complex": 1}
        assert small.call_count == 2
        assert large.call_count == 1
