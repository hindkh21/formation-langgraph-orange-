"""Tools shared across brands, plus brand-specific tools.

Shared tools (`get_order_status`, `get_loyalty_tier`) are provided fully
implemented - they read from the mock JSON fixtures in `../data/` and are
the same for every NovaGroup brand, so they belong in the registry's shared
tool list rather than being copy-pasted into each brand config.

Brand-specific tools are NOT shared: each brand needs its own. NovaTech's
tool (`check_warranty_status`) is the reference implementation; NovaStyle
and NovaHome follow the same pattern.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

from langchain_core.tools import tool

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _load_json(filename: str) -> dict:
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def _parse_date(value: str) -> date | None:
    """Parse an ISO date ('2026-11-20' or '2026-11-20T10:00:00'); None if invalid."""
    try:
        return datetime.fromisoformat(value).date()
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# Shared tools - provided, do not need changes.
# --------------------------------------------------------------------------


@tool
def get_order_status(order_id: str) -> str:
    """Look up the shipping status of a NovaGroup order by its order_id."""
    orders = _load_json("mock_orders.json")
    order = orders.get(order_id)
    if order is None:
        return f"No order found with id '{order_id}'."
    return (
        f"Order {order_id} ({order['brand']}): {order['status']}, "
        f"{order['item']}, last update: {order['last_update']}."
    )


@tool
def get_loyalty_tier(customer_id: str) -> str:
    """Look up a customer's NovaGroup loyalty tier by their customer_id."""
    customers = _load_json("mock_customers.json")
    customer = customers.get(customer_id)
    if customer is None:
        return f"No customer found with id '{customer_id}'."
    return f"Customer {customer_id} is in loyalty tier: {customer['loyalty_tier']}."


# --------------------------------------------------------------------------
# Brand-specific tools.
# --------------------------------------------------------------------------


@tool
def check_warranty_status(order_id: str) -> str:
    """[NovaTech] Check whether an electronics order is still under warranty.

    Reference implementation - this is the pattern followed by the
    brand-specific tools for NovaStyle and NovaHome.
    """
    orders = _load_json("mock_orders.json")
    order = orders.get(order_id)
    if order is None:
        return f"No order found with id '{order_id}'."
    if order["brand"] != "NovaTech":
        return f"Order {order_id} is not a NovaTech order."
    return (
        f"Order {order_id}: warranty_months={order.get('warranty_months', 0)}. "
        f"(Mock rule: covered if warranty_months > 0.)"
    )


RETURN_WINDOW_DAYS = 30  # NovaStyle policy: return or size exchange within 30 days


@tool
def suggest_return_options(order_id: str) -> str:
    """[NovaStyle] Explain return/exchange options for a fashion order.

    Use when a NovaStyle customer wants to return an item or exchange it
    for a different size. Fashion items can be returned or exchanged within
    30 days of the order's last update.
    """
    orders = _load_json("mock_orders.json")
    order = orders.get(order_id)
    if order is None:
        return f"No order found with id '{order_id}'."
    if order["brand"] != "NovaStyle":
        return f"Order {order_id} is not a NovaStyle order."

    last_update = _parse_date(order.get("last_update"))
    if last_update is None:
        return (
            f"Order {order_id}: cannot read the order date "
            f"('{order.get('last_update')}'); please check with a supervisor."
        )

    days_elapsed = (date.today() - last_update).days
    days_left = RETURN_WINDOW_DAYS - days_elapsed
    if days_left >= 0:
        return (
            f"Order {order_id} ({order['item']}): eligible for a return or a "
            f"size exchange, {days_left} day(s) left in the "
            f"{RETURN_WINDOW_DAYS}-day window (last update: {last_update})."
        )
    return (
        f"Order {order_id} ({order['item']}): the {RETURN_WINDOW_DAYS}-day "
        f"return/exchange window closed {-days_left} day(s) ago "
        f"(last update: {last_update}). No return or exchange possible."
    )


@tool
def get_delivery_slot(order_id: str) -> str:
    """[NovaHome] Suggest a delivery slot for a large home-goods order.

    Use when a NovaHome customer asks when their furniture or appliance
    will be delivered. Large items need a scheduled slot, not a courier drop-off.
    """
    orders = _load_json("mock_orders.json")
    order = orders.get(order_id)
    if order is None:
        return f"No order found with id '{order_id}'."
    if order["brand"] != "NovaHome":
        return f"Order {order_id} is not a NovaHome order."
    if str(order.get("status", "")).lower() == "delivered":
        return f"Order {order_id} ({order['item']}) is already delivered: no slot needed."

    # Mock rule: first slot = 3 days after the last update (or today), morning 8:00-12:00.
    base = _parse_date(order.get("last_update")) or date.today()
    slot_day = max(base, date.today()) + timedelta(days=3)
    return (
        f"Order {order_id} ({order['item']}): large item, scheduled delivery "
        f"required. Suggested slot: {slot_day.isoformat()} between 8:00 and 12:00 "
        f"(mock rule: 3 days after last update)."
    )