"""Incident 3 — silently swallowed tool error.

Trace symptom: for an unknown order id, the `lookup_order` tool span
returns `null` (no error shown), and the `orders` node then tells the
customer their order "is on its way". The failure was swallowed twice —
once in the tool, once in the node's blanket `except`.

RED until the tool reports "not found" honestly AND the node stops
pretending. Fix spans `src/nova_triage/tools.py` and
`src/nova_triage/agents.py`.

Run: `PYTHONPATH=src pytest tests/test_incident_3_silent_error.py -v`
"""

from __future__ import annotations

import pytest

from nova_triage.tools import lookup_order
from nova_triage.tracing import run_traced


class TestLookupOrderTool:
    def test_known_order_returns_the_record(self):
        record = lookup_order.invoke({"order_id": "NG-1001"})
        assert record["state"] == "delivered"

    def test_unknown_order_does_not_return_a_bare_none(self):
        result = lookup_order.invoke({"order_id": "NG-9999"})
        assert result is not None, "the tool swallowed the miss and returned None"
        # However you model 'not found', it must be inspectable — not None.


@pytest.mark.asyncio
async def test_unknown_order_is_reported_honestly(graph):
    result, collector = await run_traced(graph, "Where is my order NG-9999? I ordered it two weeks ago")
    assert result is not None
    answer = result["messages"][-1].content.lower()
    assert "couldn't find" in answer or "could not find" in answer or "no record" in answer
    assert "on its way" not in answer

    tool_spans = collector.tool_calls("lookup_order")
    assert tool_spans, "lookup_order was never called"
    assert tool_spans[0].output is not None


@pytest.mark.asyncio
async def test_known_order_still_answered_correctly(graph):
    result, _ = await run_traced(graph, "Where is my order NG-1001?")
    assert result is not None
    assert "delivered" in result["messages"][-1].content.lower()
