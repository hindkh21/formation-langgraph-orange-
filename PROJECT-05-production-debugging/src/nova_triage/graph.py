"""Wires the supervisor + specialists into one async `StateGraph`.

✅ PROVIDED. The graph topology is correct — none of the four open
incidents is a missing edge or a wrong node name. (Incident 5 *manifests*
on the `tech -> tech` retry edge below, but its root cause is in how a
node decides to loop, not in the edge itself.)
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .agents import make_billing_node, make_orders_node, make_tech_node
from .router import router_node
from .state import TriageState

DEFAULT_MODEL = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"


def _route_by_intent(state) -> str:
    return {"billing": "billing", "tech": "tech", "orders": "orders"}.get(state.get("intent"), "orders")


def _route_after_tech(state) -> str:
    return "tech" if state.get("scratch", {}).get("retry") else END


def build_graph(model: str | object = DEFAULT_MODEL):
    """Compile the triage graph. Pass a chat-model instance in tests."""
    graph = StateGraph(TriageState)
    graph.add_node("router", router_node)
    graph.add_node("billing", make_billing_node())
    graph.add_node("tech", make_tech_node(model))
    graph.add_node("orders", make_orders_node())

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router", _route_by_intent, {"billing": "billing", "tech": "tech", "orders": "orders"}
    )
    graph.add_edge("billing", END)
    graph.add_conditional_edges("tech", _route_after_tech, {"tech": "tech", END: END})
    graph.add_edge("orders", END)

    return graph.compile()
