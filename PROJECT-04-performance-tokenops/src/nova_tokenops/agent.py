"""Assembles the Nova Assistant with its TokenOps optimization stack.

``build_agent`` puts the three middleware levers together in one agent.
The order they go in the ``middleware`` list is a real decision, not
cosmetic — see the TODO.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from .budget import CostTrackingMiddleware
from .cache import ResponseCacheMiddleware
from .router import ModelRouterMiddleware

DEFAULT_MODEL = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"

SYSTEM_PROMPT = (
    "You are the Nova Assistant, NovaGroup's customer-support agent. "
    "Answer clearly and concisely. If you don't know something, say so — "
    "don't invent order numbers, prices, or policy details."
)


def build_agent(
    *,
    model: str | BaseChatModel = DEFAULT_MODEL,
    small_model: str | BaseChatModel = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0",
    large_model: str | BaseChatModel = "bedrock:eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
    budget_usd: float | None = None,
    tools: list | None = None,
    checkpointer=None,
):
    """Build the optimized Nova Assistant agent.

    # TODO:
    # 1. Create the three middlewares:
    #      cache  = ResponseCacheMiddleware()
    #      router = ModelRouterMiddleware(small_model, large_model)
    #      budget = CostTrackingMiddleware(budget_usd=budget_usd)
    # 2. Return create_agent(
    #        model=model,
    #        tools=tools or [],
    #        system_prompt=SYSTEM_PROMPT,
    #        middleware=[cache, router, budget],
    #        checkpointer=checkpointer,
    #    )
    #
    # Why THIS middleware order:
    #   * cache first  -> its wrap_model_call is the OUTERMOST wrapper, so a
    #     cache hit returns before the router even looks at the request and
    #     before any model call happens.
    #   * router next  -> on a cache miss it picks the model for the real
    #     call.
    #   * budget last  -> its after_model hook sees the final response
    #     (cache hit or fresh) and prices it; its before_model hook can
    #     jump_to "end" once the per-thread ceiling is reached.
    # Try [budget, cache, router] too and watch what breaks — it's a good
    # way to see how wrap/before/after hooks compose.
    """
        # 1. The three TokenOps levers.
    cache = ResponseCacheMiddleware()
    router = ModelRouterMiddleware(small_model, large_model)
    budget = CostTrackingMiddleware(budget_usd=budget_usd)

    # 2. Order matters (see docstring):
    #    - cache first: outermost wrap_model_call, a hit returns before the
    #      router looks at the request and before any model call;
    #    - router next: on a miss, picks the model for the real call;
    #    - budget last: prices the final response (hit or fresh) and can
    #      stop the graph once the ceiling is reached.
    return create_agent(
        model=model,
        tools=tools or [],
        system_prompt=SYSTEM_PROMPT,
        middleware=[cache, router, budget],
        checkpointer=checkpointer,
    )
