"""Incident 2 — no trace identity.

Trace symptom: every run is named "agent", with no tags and no metadata,
so in LangSmith you cannot filter 12k runs down to "novahome / billing /
gold tier", and you cannot group spans to build a per-node dashboard.

RED until `traced_config` gives each run a name, tags and metadata. Fix
lives in `src/nova_triage/config.py`.

Run: `PYTHONPATH=src pytest tests/test_incident_2_trace_hygiene.py -v`
"""

from __future__ import annotations

import pytest

from nova_triage.config import traced_config
from nova_triage.tracing import run_traced

INCIDENT = {
    "id": "INC-02",
    "brand": "novahome",
    "tier": "gold",
    "expected_intent": "billing",
    "query": "I was double-charged for order NG-1002 last Tuesday",
}


class TestTracedConfig:
    def test_run_name_reflects_the_intent(self):
        assert traced_config(INCIDENT)["run_name"] == "triage:billing"

    def test_tags_include_brand_intent_tier_env(self):
        tags = set(traced_config(INCIDENT)["tags"])
        assert {"env:prod", "brand:novahome", "intent:billing", "tier:gold"} <= tags

    def test_metadata_carries_incident_id_and_brand(self):
        meta = traced_config(INCIDENT)["metadata"]
        assert meta["incident_id"] == "INC-02"
        assert meta["brand"] == "novahome"
        assert meta["customer_tier"] == "gold"

    def test_tier_defaults_to_standard(self):
        cfg = traced_config({"id": "X", "brand": "novatech", "expected_intent": "orders"})
        assert "tier:standard" in cfg["tags"]
        assert cfg["metadata"]["customer_tier"] == "standard"


@pytest.mark.asyncio
async def test_identity_propagates_into_the_trace(graph):
    result, collector = await run_traced(graph, INCIDENT["query"], config=traced_config(INCIDENT))
    assert result is not None
    assert collector.root is not None
    assert collector.root.name == "triage:billing"
    assert "brand:novahome" in collector.root.tags

    node_spans = [s for s in collector.spans if s.kind == "node"]
    assert node_spans, "no node spans captured"
    assert all("brand:novahome" in s.tags for s in node_spans), (
        "tags did not propagate to child spans"
    )
