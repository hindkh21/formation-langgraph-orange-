"""Lever 3/4 - per-thread cost accounting and a hard budget ceiling.

Two hooks on one middleware:

* ``after_model`` runs after every model response: read its token usage,
  price it with ``pricing.cost_usd``, and add it to a running total kept
  in the agent state (so it survives across turns of the same thread when
  a checkpointer is attached).
* ``before_model`` runs before every model call: if the running total has
  already reached the budget, short-circuit the whole graph with
  ``jump_to: "end"`` instead of spending more.

The built-in ``ModelCallLimitMiddleware`` caps the *number* of calls; this
caps the *cost*, which is what Finance actually asked for.
"""

from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage
from typing_extensions import NotRequired

from .pricing import cost_usd, model_id_of, usage_of


class BudgetState(AgentState):
    """``AgentState`` + the two counters this middleware maintains.

    Both are ``NotRequired``: a brand-new thread starts with neither key,
    and the hooks below must treat "missing" as "zero". - PROVIDED.
    """

    spent_usd: NotRequired[float]
    model_calls: NotRequired[int]


def price_message(message: AIMessage) -> float:
    """USD cost of a single AI message, from its usage metadata + model id.

    - PROVIDED - pure function, already covered by a test. The hooks just
    wire it into the agent lifecycle. A response the cache middleware
    re-served (tagged via ``mark_cache_hit``) is priced at $0: it was paid
    for the first time it was produced, not now.
    """
    meta = getattr(message, "response_metadata", None) or {}
    if meta.get("nova_cache") == "hit":
        return 0.0
    input_tokens, output_tokens = usage_of(message)
    return cost_usd(model_id_of(message), input_tokens, output_tokens)


class CostTrackingMiddleware(AgentMiddleware):
    """Accumulates spend per thread and enforces an optional ceiling."""

    state_schema = BudgetState

    def __init__(self, budget_usd: float | None = None) -> None:
        super().__init__()
        # None => track spend but never block.
        self.budget_usd = budget_usd

    def after_model(self, state, runtime):
        """Add the just-produced response's cost to the running total."""
        # 1. The AI message the model just added.
        message = state["messages"][-1]

        # 2. Its cost ($0 if it was re-served by the cache).
        delta = price_message(message)

        # 3. Return only the changed keys; LangGraph merges them into the state.
        #    Missing keys (brand-new thread) count as zero.
        return {
            "spent_usd": state.get("spent_usd", 0.0) + delta,
            "model_calls": state.get("model_calls", 0) + 1,
        }

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        """Block the next model call if the budget is already spent."""
        # 1. No ceiling configured: track only, never block.
        if self.budget_usd is None:
            return None

        # 2. Budget reached: answer with a short message and stop the graph,
        #    without making the model call.
        spent = state.get("spent_usd", 0.0)
        if spent >= self.budget_usd:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "The budget for this conversation has been reached "
                            f"(${spent:.4f} of ${self.budget_usd:.4f}). "
                            "Please start a new conversation."
                        )
                    )
                ],
                "jump_to": "end",
            }

        # 3. Under budget: let the call proceed.
        return None