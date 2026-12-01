"""Tests for lever 3 — cost tracking + budget ceiling (src/nova_tokenops/budget.py).

Run with: `pytest tests/test_budget.py -v`

No API key. `CountingModel` returns fixed `usage_metadata`, so the cost of
each call is known exactly (Bedrock Claude Haiku 4.5 pricing):
    input  100 tok @ $1.00 / Mtok  = $0.0001
    output  20 tok @ $5.00 / Mtok  = $0.0001
    -------------------------------------------
    per call                        = $0.0002
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from nova_tokenops.budget import CostTrackingMiddleware, price_message

from .conftest import CountingModel

PER_CALL_USD = 0.0002


class TestPriceMessage:
    """Provided pure function — should pass immediately."""

    def test_prices_from_usage_and_model(self):
        msg = AIMessage(
            content="x",
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            response_metadata={"model_name": "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"},
        )
        assert abs(price_message(msg) - PER_CALL_USD) < 1e-12

    def test_large_model_costs_more(self):
        small = AIMessage(
            content="x",
            usage_metadata={"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000},
            response_metadata={"model_name": "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"},
        )
        large = AIMessage(
            content="x",
            usage_metadata={"input_tokens": 1000, "output_tokens": 1000, "total_tokens": 2000},
            response_metadata={"model_name": "bedrock:eu.anthropic.claude-sonnet-4-5-20250929-v1:0"},
        )
        assert price_message(large) > price_message(small)

    def test_cache_hit_is_free(self):
        msg = AIMessage(
            content="x",
            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            response_metadata={"model_name": "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0", "nova_cache": "hit"},
        )
        assert price_message(msg) == 0.0


class TestBudgetWiring:
    def test_is_agent_middleware_with_state_schema(self):
        mw = CostTrackingMiddleware()
        assert isinstance(mw, AgentMiddleware)
        assert mw.state_schema is not None


class TestCostAccounting:
    def test_spend_accumulates_in_state(self):
        model = CountingModel()
        agent = create_agent(model=model, tools=[], middleware=[CostTrackingMiddleware()])
        result = agent.invoke({"messages": [HumanMessage(content="hello")]})
        assert result["model_calls"] == 1
        assert abs(result["spent_usd"] - PER_CALL_USD) < 1e-9

    def test_spend_accumulates_across_turns_on_a_thread(self):
        model = CountingModel()
        agent = create_agent(
            model=model,
            tools=[],
            middleware=[CostTrackingMiddleware()],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "t1"}}
        agent.invoke({"messages": [HumanMessage(content="one")]}, config)
        result = agent.invoke({"messages": [HumanMessage(content="two")]}, config)
        assert result["model_calls"] == 2
        assert abs(result["spent_usd"] - 2 * PER_CALL_USD) < 1e-9


class TestBudgetCeiling:
    def test_blocks_further_calls_once_budget_reached(self):
        model = CountingModel()
        # Budget covers roughly half a call: 0 spent lets the first through,
        # one call's spend then trips the ceiling for the second.
        agent = create_agent(
            model=model,
            tools=[],
            middleware=[CostTrackingMiddleware(budget_usd=PER_CALL_USD / 2)],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "t1"}}

        first = agent.invoke({"messages": [HumanMessage(content="one")]}, config)
        assert model.call_count == 1
        assert first["messages"][-1].content != ""

        second = agent.invoke({"messages": [HumanMessage(content="two")]}, config)
        # Model was NOT called again; the graph short-circuited.
        assert model.call_count == 1
        assert "budget" in second["messages"][-1].content.lower()

    def test_no_budget_means_never_blocks(self):
        model = CountingModel()
        agent = create_agent(
            model=model,
            tools=[],
            middleware=[CostTrackingMiddleware(budget_usd=None)],
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "t1"}}
        for _ in range(5):
            agent.invoke({"messages": [HumanMessage(content="go")]}, config)
        assert model.call_count == 5
