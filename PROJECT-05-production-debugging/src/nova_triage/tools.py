"""Tools the specialist nodes call.

⚠️ One of the four open incidents has a root cause in this file. Nothing
here crashes — that's the point. The trace shows you what actually comes
back.
"""

from __future__ import annotations

import json
import random

from langchain_core.tools import tool

from .paths import DATA_DIR


def _orders() -> dict:
    with open(DATA_DIR / "orders.json", encoding="utf-8") as f:
        return json.load(f)


@tool
def lookup_order(order_id: str) -> dict:
    """Look up an order by its id.

    Returns the order record with `found=True`, or, if the id does not
    exist, an explicit `{"found": False, ...}` record. Never returns None:
    an unknown order must never be mistaken for an order in transit.
    """
    orders = _orders()
    if order_id not in orders:
        return {
            "found": False,
            "order_id": order_id,
            "error": f"Order {order_id} not found.",
        }
    return {"found": True, "order_id": order_id, **orders[order_id]}


def _diagnostic_call(component: str) -> str:
    """The actual (flaky) call to the diagnostic service. Split out so it's
    easy to stub in tests. Fails ~1 call in 2 with a transient error — that
    flakiness is realistic and is NOT the bug you're hunting."""
    if random.random() < 0.5:
        raise ConnectionError(f"diagnostic service unreachable for {component!r}")
    return f"{component}: all checks passed"


@tool
def run_diagnostic(component: str) -> str:
    """Run a remote diagnostic against an infrastructure component."""
    return _diagnostic_call(component)


@tool
def issue_refund(order_id: str, amount_eur: float) -> str:
    """Issue a refund for an order. Provided, works."""
    return f"Refund of EUR {amount_eur:.2f} queued for order {order_id}."
