"""Incident 5 — retry storm.

Trace symptom: on runs where `run_diagnostic` fails, the `tech` node and
its tool span repeat over and over until the graph hits its recursion
limit and the whole run errors out — the customer gets nothing.

These are RED until you cap the retries and add a graceful fallback.
The fix lives in `src/nova_triage/agents.py` (`MAX_TECH_ATTEMPTS` is
already defined for you).

Run: `PYTHONPATH=src pytest tests/test_incident_5_retry_storm.py -v`
"""

from __future__ import annotations

import pytest

from nova_triage.agents import MAX_TECH_ATTEMPTS
from nova_triage.tracing import run_traced

QUERY = "Your checkout page keeps throwing 500 errors and I can't pay, this is urgent"


@pytest.mark.asyncio
async def test_run_does_not_error_when_diagnostic_always_fails(graph, always_failing_diagnostic):
    result, collector = await run_traced(graph, QUERY)
    assert collector.errors == [], f"run errored: {[e.error for e in collector.errors]}"
    assert result is not None


@pytest.mark.asyncio
async def test_diagnostic_is_not_retried_forever(graph, always_failing_diagnostic):
    _, collector = await run_traced(graph, QUERY)
    attempts = len(collector.tool_calls("run_diagnostic"))
    assert attempts <= MAX_TECH_ATTEMPTS, f"run_diagnostic was attempted {attempts} times"


@pytest.mark.asyncio
async def test_customer_gets_a_graceful_fallback(graph, always_failing_diagnostic):
    result, _ = await run_traced(graph, QUERY)
    assert result is not None
    answer = result["messages"][-1].content.lower()
    assert "infrastructure" in answer or "ticket" in answer
    # Not the raw internal retry chatter.
    assert "attempt" not in answer


@pytest.mark.asyncio
async def test_happy_path_still_works(graph, always_ok_diagnostic):
    result, collector = await run_traced(graph, QUERY)
    assert collector.errors == []
    assert result is not None
    assert len(collector.tool_calls("run_diagnostic")) == 1
