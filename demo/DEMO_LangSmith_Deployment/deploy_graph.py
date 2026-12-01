"""Entrypoint for LangSmith Deployment (`langgraph dev` / `langgraph up`).

`novagroup_support.agent.build_agent(brand_id)` takes a plain string
argument, not the `(config, runtime)` signature the LangGraph server calls
a factory with (see `langgraph.json`'s "graphs" entry). This file is the
whole adaptation needed — no change to the agent itself.

The server inspects this function's type annotations to decide what to
inject, so `config` here can safely stay optional/untyped: we only use it
to let a deployed caller switch brands via
`configurable: {"brand_id": "novastyle"}`, defaulting to "novatech" so the
demo works with zero configuration too.
"""

from __future__ import annotations

from novagroup_support.agent import build_agent


async def make_graph(config: dict | None = None):
    brand_id = (config or {}).get("configurable", {}).get("brand_id", "novatech")
    return build_agent(brand_id)
