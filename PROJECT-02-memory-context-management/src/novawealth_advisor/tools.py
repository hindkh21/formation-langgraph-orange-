"""Tools available to the advisor, gated per conversation step by the
Skill Registry (see `skills.py`) - nothing here is bound directly to the
agent, it's only ever exposed through a `SkillConfig`.

Two ways a client's risk profile ends up in long-term memory, and they're
deliberately different:

1. **Explicit**: during onboarding, the model calls `save_risk_profile`
   right after the client answers the risk questionnaire. Immediate,
   structured, no ambiguity.
2. **Implicit**: later, during an ordinary market-update chat, a client
   might casually reveal something risk-relevant ("I get nervous when my
   portfolio drops, I'm close to retirement") without ever going through
   the questionnaire again. `ContextCompressionMiddleware` (see
   `middleware.py`) is what catches that - not a tool, a background
   process that runs when the context grows large.

Both paths write to the same place (the long-term `Store`, namespaced by
`client_id`), which is exactly why `save_risk_profile` is provided as your
reference for the persistence shape `ContextCompressionMiddleware` must
also produce.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from langchain.tools import ToolRuntime, tool

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TAX_RATE = 0.15  # Mock rule: flat 15% long-term capital gains estimate.


@dataclass
class AdvisorContext:
    """Per-invocation context: which client is this conversation with?"""

    client_id: str


def _load_json(filename: str) -> dict:
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return json.load(f)


def _format_fields(record) -> str:
    """Turn a JSON record into a readable 'key: value, ...' string."""
    if isinstance(record, dict):
        return ", ".join(f"{key}: {value}" for key, value in record.items())
    return str(record)


def _get_client_portfolio(client_id: str) -> dict | None:
    """Return the client's portfolio from the fixtures, or None if unknown."""
    portfolios = _load_json("mock_portfolios.json")
    return portfolios.get(client_id)


# --------------------------------------------------------------------------
# Onboarding - provided, fully wired reference.
# --------------------------------------------------------------------------


@tool
def save_risk_profile(
    risk_tolerance: str,
    horizon_years: int,
    runtime: ToolRuntime[AdvisorContext],
) -> str:
    """Persist the client's risk profile after the onboarding questionnaire.

    Args:
        risk_tolerance: One of "conservative", "moderate", "aggressive".
        horizon_years: Investment horizon in years.
    """
    assert runtime.store is not None
    runtime.store.put(
        (runtime.context.client_id, "profile"),
        "risk_profile",
        {"risk_tolerance": risk_tolerance, "horizon_years": horizon_years},
    )
    return (
        f"Saved: risk_tolerance={risk_tolerance}, horizon_years={horizon_years}. "
        f"This will be remembered across future conversations."
    )


# --------------------------------------------------------------------------
# Market update.
# --------------------------------------------------------------------------


@tool
def get_market_snapshot(symbol: str) -> str:
    """Get today's price movement for a market symbol (e.g. SPX, NDX).

    Use during a market update, before commenting on any market move.
    """
    data = _load_json("mock_market.json")
    quotes = data.get("symbols", data)  # supports a flat or a nested fixture
    quote = quotes.get(symbol.upper()) or quotes.get(symbol)
    if quote is None:
        return (
            f"No market data found for symbol '{symbol}'. "
            f"Available symbols: {sorted(quotes)}."
        )
    return f"Market snapshot for {symbol.upper()}: {_format_fields(quote)}."


# --------------------------------------------------------------------------
# Portfolio review.
# --------------------------------------------------------------------------


@tool
def get_portfolio_summary(runtime: ToolRuntime[AdvisorContext]) -> str:
    """Summarize the client's current portfolio allocation.

    Use during a portfolio review, before any rebalancing discussion.
    """
    client_id = runtime.context.client_id
    portfolio = _get_client_portfolio(client_id)
    if portfolio is None:
        return f"No portfolio found for client '{client_id}'."
    return f"Portfolio of client {client_id}: {_format_fields(portfolio)}."


@tool
def estimate_tax_impact(runtime: ToolRuntime[AdvisorContext]) -> str:
    """[Mock] Estimate the tax impact of rebalancing the client's portfolio.

    Use BEFORE recommending any sale or rebalancing.
    """
    client_id = runtime.context.client_id
    portfolio = _get_client_portfolio(client_id)
    if portfolio is None:
        return f"No portfolio found for client '{client_id}'."

    gains_pct = portfolio.get("unrealized_gains_pct")
    if gains_pct is None:
        return (
            f"Client {client_id}: no unrealized gains data available, "
            f"cannot estimate the tax impact."
        )

    tax_pct = round(gains_pct * TAX_RATE, 2)
    return (
        f"Client {client_id}: rebalancing could realize ~{gains_pct}% in gains, "
        f"taxed at an assumed {int(TAX_RATE * 100)}% long-term rate, roughly "
        f"{tax_pct}% of portfolio value. Not tax advice; consult a professional."
    )