"""Step 1 — the graph factory (`deploy_graph.py`)."""

from __future__ import annotations

import asyncio
import inspect
import typing

import pytest

import deploy_graph
from deploy_graph import DEFAULT_BRAND_ID, make_graph, resolve_brand_id


@pytest.mark.parametrize(
    "config",
    [None, {}, {"configurable": {}}, {"configurable": {"brand_id": None}}, {"configurable": {"brand_id": ""}}],
)
def test_missing_brand_falls_back_to_default(config):
    assert resolve_brand_id(config) == DEFAULT_BRAND_ID == "novatech"


@pytest.mark.parametrize("brand_id", ["novatech", "novastyle", "novahome"])
def test_known_brands_pass_through(brand_id):
    assert resolve_brand_id({"configurable": {"brand_id": brand_id}}) == brand_id


def test_brand_is_normalised():
    assert resolve_brand_id({"configurable": {"brand_id": "  NovaStyle "}}) == "novastyle"


def test_unknown_brand_fails_loudly_with_a_helpful_message():
    with pytest.raises(ValueError) as exc:
        resolve_brand_id({"configurable": {"brand_id": "novagarden"}})
    message = str(exc.value)
    assert "novagarden" in message
    for known in ("novatech", "novastyle", "novahome"):
        assert known in message, "the error must list the valid brands"


def test_make_graph_builds_the_requested_brand(monkeypatch):
    built = []
    monkeypatch.setattr(deploy_graph, "build_agent", lambda brand_id: built.append(brand_id) or f"graph:{brand_id}")
    graph = asyncio.run(make_graph({"configurable": {"brand_id": "novahome"}}))
    assert built == ["novahome"]
    assert graph == "graph:novahome"


def test_make_graph_rejects_unknown_brand(monkeypatch):
    monkeypatch.setattr(deploy_graph, "build_agent", lambda brand_id: pytest.fail("must not build"))
    with pytest.raises(ValueError):
        asyncio.run(make_graph({"configurable": {"brand_id": "nope"}}))


def test_make_graph_has_the_signature_the_server_expects():
    """The server inspects type hints: one non-ServerRuntime parameter receives the config."""
    params = list(inspect.signature(make_graph).parameters)
    assert len(params) == 1, "make_graph(config) — exactly one parameter"
    hints = typing.get_type_hints(make_graph)
    assert "config" in hints, "annotate the parameter (e.g. `config: RunnableConfig`)"


def test_make_graph_returns_a_real_agent_offline():
    """Building the agent must not need the network (no model call at build time)."""
    graph = asyncio.run(make_graph({"configurable": {"brand_id": "novastyle"}}))
    assert hasattr(graph, "invoke") and hasattr(graph, "astream")
