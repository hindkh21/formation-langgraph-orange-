"""Per-run tracing config - the identity each run carries into LangSmith.

Incident 2's root cause was in this file: every run went out as
`run_name="agent"` with no tags and no metadata, so the LangSmith project
was 12,000 undifferentiated runs you couldn't filter by brand, slice by
intent, or turn into a per-node cost / error-rate dashboard.
"""

from __future__ import annotations


def traced_config(incident: dict) -> dict:
    """Build the `config` dict passed to the graph when replaying `incident`.

    Gives every run an identity so it's findable in LangSmith:
    a meaningful run_name, filterable tags, and searchable metadata.
    LangGraph propagates tags + metadata to every child span.
    """
    brand = incident["brand"]
    intent = incident["expected_intent"]
    tier = incident.get("tier", "standard")

    return {
        "run_name": f"triage:{intent}",
        "tags": [
            "env:prod",
            f"brand:{brand}",
            f"intent:{intent}",
            f"tier:{tier}",
        ],
        "metadata": {
            "incident_id": incident["id"],
            "brand": brand,
            "customer_tier": tier,
        },
    }