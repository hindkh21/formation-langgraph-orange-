"""Tools shared across brands, plus brand-specific tools.

Copied here from PROJECT-01's reference solution for the LangSmith
Deployment demo (self-contained, no changes to the exercise itself).
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.tools import tool

# This demo folder is flat: novagroup_support/ and data/ are siblings.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _load_json(filename: str) -> dict:
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Shared tools.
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
    """[NovaTech] Check whether an electronics order is still under warranty."""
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


@tool
def suggest_return_options(order_id: str) -> str:
    """[NovaStyle] Explain return/exchange options for a fashion order."""
    orders = _load_json("mock_orders.json")
    order = orders.get(order_id)
    if order is None:
        return f"No order found with id '{order_id}'."
    if order["brand"] != "NovaStyle":
        return f"Order {order_id} is not a NovaStyle order."
    return (
        f"Order {order_id}: return or exchange available within 30 days of "
        f"{order['last_update']} (mock rule)."
    )


@tool
def get_delivery_slot(order_id: str) -> str:
    """[NovaHome] Suggest a delivery slot for a large home-goods order."""
    orders = _load_json("mock_orders.json")
    order = orders.get(order_id)
    if order is None:
        return f"No order found with id '{order_id}'."
    if order["brand"] != "NovaHome":
        return f"Order {order_id} is not a NovaHome order."
    return f"Order {order_id}: next available delivery slot is tomorrow 9am-12pm (mock)."
