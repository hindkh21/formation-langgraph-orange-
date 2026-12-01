"""Custom agent state — provided, no changes needed here.

`create_agent`'s default `AgentState` only tracks `messages`. Middleware can
extend it by declaring a `state_schema` (see `middleware.py`) — this module
defines the extra fields our two custom middlewares need:

- `current_step`: which stage of the conversation we're in
  ("onboarding" / "market_update" / "portfolio_review"). Set by whoever
  drives the conversation (see `main.py`); read by `DynamicSkillMiddleware`
  to decide which tools/prompt fragment to expose.
- `risk_profile`: the durable facts extracted from the conversation so far
  (risk tolerance, investment horizon...). Written by
  `ContextCompressionMiddleware` when it compresses the history; also the
  in-memory mirror of what's persisted to the long-term `Store`.

Both fields are `NotRequired` — the graph must work even when a caller
doesn't pass them (e.g. the very first message of a brand-new client).
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentState
from typing_extensions import NotRequired


class AdvisorState(AgentState):
    """`AgentState` + NovaWealth-specific fields."""

    current_step: NotRequired[str]
    risk_profile: NotRequired[dict[str, Any]]
