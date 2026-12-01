"""Incident 1 — misrouting. ✅ Already fixed; these pass out of the box.

They're here as the template: this is what "green" looks like for one
incident, and `POSTMORTEM.md` row 1 is the matching write-up.

Run: `PYTHONPATH=src pytest tests/test_incident_1_routing.py -v`
"""

from __future__ import annotations

import pytest

from nova_triage.router import classify_intent
from nova_triage.tracing import run_traced


class TestClassifyIntent:
    def test_refund_on_an_order_is_billing_not_orders(self):
        # The exact phrasing from INC-01: mentions "refund" AND "order" AND
        # "arrived". Billing must win.
        assert classify_intent("I want a refund on my order NG-1001, it arrived broken") == "billing"

    def test_double_charge_is_billing(self):
        assert classify_intent("I was double-charged for order NG-1002 last Tuesday") == "billing"

    def test_where_is_my_order_is_orders(self):
        assert classify_intent("Where is my order NG-9999?") == "orders"

    def test_500_error_is_tech(self):
        assert classify_intent("Your checkout page keeps throwing 500 errors") == "tech"


@pytest.mark.asyncio
async def test_refund_incident_reaches_the_billing_node(graph):
    result, collector = await run_traced(
        graph, "I want a refund on my order NG-1001, it arrived broken"
    )
    assert result is not None
    assert result["intent"] == "billing"
    assert "billing" in collector.nodes_visited
    assert "orders" not in collector.nodes_visited
    assert "refund" in result["messages"][-1].content.lower()
