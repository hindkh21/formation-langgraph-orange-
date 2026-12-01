"""The graph's shared state — ✅ PROVIDED, no changes needed.

`messages` uses the `add_messages` reducer (append semantics + id-based
dedup). The other fields are plain: last-writer-wins.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import Annotated, NotRequired, TypedDict


class TriageState(TypedDict):
    """State passed between the supervisor and the specialist nodes."""

    messages: Annotated[list[AnyMessage], add_messages]

    # Set by the router; read by the graph's conditional edge.
    intent: NotRequired[str]
    brand: NotRequired[str]

    # Bounded-retry bookkeeping for the tech specialist's tool loop.
    tech_attempts: NotRequired[int]

    # Free-form scratch space some nodes use.
    scratch: NotRequired[dict[str, Any]]
