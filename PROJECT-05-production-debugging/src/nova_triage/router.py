"""The supervisor: classify each incoming message and pick a specialist.

✅ Incident 1 was diagnosed and fixed in this file — see `POSTMORTEM.md`
row 1 for the trace evidence and the one-line change. It's here as the
worked example: that's the shape your other four write-ups should take.
"""

from __future__ import annotations

import re

INTENTS = ("billing", "tech", "orders", "general")

# Ordered rules — FIRST match wins. Order matters: a "refund on my order
# that arrived broken" is a billing case, not an orders case.
#
# ✅ FIXED (incident 1): the billing rule used to sit *below* the orders
# rule, so any message that also mentioned "order" / "arrived" was routed
# to `orders` — which has no refund tool — and the customer bounced. The
# fix is purely the order of these tuples.
_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("billing", re.compile(r"\b(refund|reimburse|reimbursement|charged|double-charged|invoice|payment|billing)\b", re.I)),
    ("tech", re.compile(r"\b(crash(?:es|ing)?|error|500|bug|not working|can't log in|cannot log in|diagnostic|is down|very slow)\b", re.I)),
    ("orders", re.compile(r"\b(where is|track|tracking|delivery|shipping|order status|arrived|dispatched)\b", re.I)),
]

_BRANDS = ("novatech", "novastyle", "novahome", "novawealth")


def classify_intent(text: str) -> str:
    """Return one of INTENTS for a raw customer message."""
    for intent, pattern in _RULES:
        if pattern.search(text):
            return intent
    return "general"


def detect_brand(text: str) -> str:
    lowered = text.lower()
    for brand in _BRANDS:
        if brand in lowered:
            return brand
    return "novagroup"


async def router_node(state, config=None):
    """Supervisor node: read the latest human message, set `intent` + `brand`."""
    text = state["messages"][-1].content
    if not isinstance(text, str):
        text = str(text)
    return {"intent": classify_intent(text), "brand": detect_brand(text)}
