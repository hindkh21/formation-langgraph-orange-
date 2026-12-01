"""Incident 4 — dropped context.

Trace symptom: the `tech` node's chat-model span shows only ONE input
message — the internal "Diagnostic result: ..." line — and not the
customer's original complaint. So the model answers about the diagnostic,
never about what the customer actually reported.

RED until the tech node passes the real conversation history into the
model call. Fix lives in `src/nova_triage/agents.py`.

Run: `PYTHONPATH=src pytest tests/test_incident_4_context_drop.py -v`
"""

from __future__ import annotations

import pytest

from nova_triage.tracing import run_traced

QUERY = "The mobile app crashes every time I open my order history screen"


@pytest.mark.asyncio
async def test_model_call_includes_the_customer_message(graph, always_ok_diagnostic):
    result, collector = await run_traced(graph, QUERY)
    assert result is not None

    model_calls = collector.chat_model_calls
    assert model_calls, "the tech node never called the model"

    first_inputs = model_calls[0].inputs  # list of (role, text)
    all_text = " ".join(text for _, text in first_inputs).lower()
    assert "order history" in all_text, (
        f"the model only saw {first_inputs!r} — the customer's message was dropped"
    )


@pytest.mark.asyncio
async def test_model_still_sees_the_diagnostic_result_too(graph, always_ok_diagnostic):
    _, collector = await run_traced(graph, QUERY)
    first_inputs = collector.chat_model_calls[0].inputs
    all_text = " ".join(text for _, text in first_inputs).lower()
    assert "diagnostic result" in all_text
