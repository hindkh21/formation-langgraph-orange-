"""The three specialist nodes: billing, tech, orders.

Fixed incidents in this file:
- INC-03 (part 2): orders node no longer turns a missing order into "on its way".
- INC-04: tech node now passes the customer's own message to the model.
- INC-05: tech node enforces MAX_TECH_ATTEMPTS instead of retrying forever.

Nodes are built by factory functions so `graph.py` can inject the chat
model into the tech specialist.
"""

from __future__ import annotations

import re

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from .tools import issue_refund, lookup_order, run_diagnostic

MAX_TECH_ATTEMPTS = 2

_ORDER_ID = re.compile(r"\bNG-\d{3,}\b", re.IGNORECASE)

TECH_ESCALATION_REPLY = (
    "I'm sorry - our infrastructure diagnostic service is temporarily "
    "unavailable, so I couldn't run the checks automatically. I've opened a "
    "priority ticket with our infrastructure team, who will get back to you "
    "shortly."
)


def _as_model(model: str | BaseChatModel) -> BaseChatModel:
    return init_chat_model(model) if isinstance(model, str) else model


def _last_human_text(state) -> str:
    for message in reversed(state["messages"]):
        if message.type == "human":
            return message.content if isinstance(message.content, str) else str(message.content)
    return ""


def _order_id_from(text: str) -> str:
    match = _ORDER_ID.search(text)
    return match.group(0).upper() if match else "UNKNOWN"


# ---------------------------------------------------------------------------
# Billing - provided, works.
# ---------------------------------------------------------------------------
def make_billing_node():
    async def billing_node(state, config=None):
        order_id = _order_id_from(_last_human_text(state))
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"Thanks - I've flagged order {order_id} for a billing review and a "
                        f"refund where one is due. You'll get a confirmation email within 24 hours."
                    )
                )
            ]
        }

    return billing_node


# ---------------------------------------------------------------------------
# Tech - infrastructure diagnostics + a customer-facing reply.
# ---------------------------------------------------------------------------
def make_tech_node(model: str | BaseChatModel):
    chat = model if not isinstance(model, str) else None

    async def tech_node(state, config=None):
        nonlocal chat
        if chat is None:
            chat = _as_model(model)

        attempts = state.get("tech_attempts", 0)
        component = "checkout-service"

        # INC-05: never retry past the budget - stop and escalate instead.
        if attempts >= MAX_TECH_ATTEMPTS:
            return {
                "scratch": {**state.get("scratch", {}), "retry": False},
                "messages": [AIMessage(content=TECH_ESCALATION_REPLY)],
            }

        try:
            result = await run_diagnostic.ainvoke({"component": component}, config)
        except Exception as exc:  # noqa: BLE001 - the diagnostic service is flaky
            attempts += 1
            if attempts >= MAX_TECH_ATTEMPTS:
                # INC-05: budget exhausted -> stop the loop, answer the customer.
                return {
                    "tech_attempts": attempts,
                    "scratch": {**state.get("scratch", {}), "retry": False},
                    "messages": [AIMessage(content=TECH_ESCALATION_REPLY)],
                }
            return {
                "tech_attempts": attempts,
                "scratch": {**state.get("scratch", {}), "retry": True},
                "messages": [AIMessage(content=f"(diagnostic attempt {attempts} failed: {exc})")],
            }

        # INC-04: the model must see what the customer actually said,
        # not only the diagnostic result.
        customer_text = _last_human_text(state)
        prompt = HumanMessage(
            content=(
                f"Customer message: {customer_text}\n\n"
                f"Diagnostic result: {result}.\n\n"
                "Write a short reply to the customer that directly addresses "
                "what they described, using the diagnostic result."
            )
        )
        reply = await chat.ainvoke([prompt], config)
        return {
            "tech_attempts": 0,
            "scratch": {**state.get("scratch", {}), "retry": False},
            "messages": [AIMessage(content=reply.content)],
        }

    return tech_node


# ---------------------------------------------------------------------------
# Orders - order status lookups.
# ---------------------------------------------------------------------------
def make_orders_node():
    async def orders_node(state, config=None):
        order_id = _order_id_from(_last_human_text(state))

        if order_id == "UNKNOWN":
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "I couldn't find an order number in your message. "
                            "Could you share it (it looks like NG-1234)?"
                        )
                    )
                ]
            }

        try:
            record = await lookup_order.ainvoke({"order_id": order_id}, config)
        except Exception:  # noqa: BLE001 - a lookup failure must never sound like good news
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"Sorry, I couldn't retrieve the status of order {order_id} "
                            "right now. Please try again in a few minutes."
                        )
                    )
                ]
            }

        # INC-03: an unknown order is reported as such, never as "on its way".
        if not record or not record.get("found", True):
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"I couldn't find any order with id {order_id}. "
                            "Could you double-check the number from your confirmation email?"
                        )
                    )
                ]
            }

        return {
            "messages": [
                AIMessage(
                    content=(
                        f"Your order {order_id} ({record['item']}) is currently: "
                        f"{record['state']}. Estimated delivery {record['eta']}."
                    )
                )
            ]
        }

    return orders_node