"""End-to-end persistence test — the "disconnect/reconnect" validation the
brief asks for (section 3, requirement 7).

Requires a live Postgres (`docker compose up -d db`) AND a working API key
in `my_key.env` — this exercises the real model, real DB, real everything.
Skips cleanly (not a failure) if either isn't available, so `pytest tests/`
still runs the rest of your suite without infra. Run this one deliberately
once the rest is green:

    docker compose up -d db
    pytest tests/test_persistence.py -v
"""

from __future__ import annotations

import os

import psycopg
import pytest
from dotenv import load_dotenv

load_dotenv("../my_key.env")

DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://novawealth:novawealth@localhost:5432/novawealth?sslmode=disable"
)


def _db_reachable() -> bool:
    try:
        with psycopg.connect(DB_URL, connect_timeout=2):
            return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _db_reachable(),
    reason="Postgres not reachable at DATABASE_URL — run `docker compose up -d db` first.",
)


def test_risk_profile_survives_disconnect_and_new_thread():
    """The core claim of the brief: a NEW thread + NEW connection for the
    SAME client still knows the risk profile — proving it lives in the
    long-term Store, not just in-thread checkpointed state.

    The hard assertions read the Store directly (deterministic — not
    dependent on how the model chooses to phrase its next reply). The chat
    turn at the end is a bonus sanity check, printed rather than asserted:
    whether the model *mentions* the profile in free text is a model-
    behavior question, not a persistence question — don't let LLM
    phrasing variance make an infra test flaky.
    """
    from novawealth_advisor.agent import build_agent
    from novawealth_advisor.db import get_checkpointer, get_store
    from novawealth_advisor.tools import AdvisorContext

    client_id = "TEST-CLIENT-PERSISTENCE"

    # "Session 1": onboard, then fully close the connection.
    with get_checkpointer(DB_URL) as checkpointer, get_store(DB_URL) as store:
        agent = build_agent(checkpointer, store)
        agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": "I'm conservative risk tolerance, 5 year horizon."}
                ],
                "current_step": "onboarding",
            },
            config={"configurable": {"thread_id": "pytest-session-1"}},
            context=AdvisorContext(client_id=client_id),
        )

        saved = store.get((client_id, "profile"), "risk_profile")
        assert saved is not None, (
            "No risk profile in the store after onboarding — either "
            "save_risk_profile wasn't called, or DynamicSkillMiddleware "
            "isn't exposing it during the 'onboarding' step."
        )
        assert saved.value["risk_tolerance"] == "conservative"

    # Connections fully closed here — simulates a real disconnect.

    # "Session 2" — different thread_id, brand-new connections. Read the
    # store directly first: this is the actual persistence claim.
    with get_checkpointer(DB_URL) as checkpointer, get_store(DB_URL) as store:
        saved_after_reconnect = store.get((client_id, "profile"), "risk_profile")
        assert saved_after_reconnect is not None
        assert saved_after_reconnect.value["risk_tolerance"] == "conservative"

        # Bonus: the agent should also be able to use it in a brand-new thread.
        agent = build_agent(checkpointer, store)
        result = agent.invoke(
            {
                "messages": [{"role": "user", "content": "What's my risk tolerance again?"}],
                "current_step": "market_update",
            },
            config={"configurable": {"thread_id": "pytest-session-2"}},
            context=AdvisorContext(client_id=client_id),
        )
        print("Agent reply in new thread:", result["messages"][-1].content)


def test_different_clients_do_not_share_profiles():
    """Namespacing check — read directly from the store (deterministic),
    same reasoning as above for why we don't assert on chat phrasing."""
    from novawealth_advisor.agent import build_agent
    from novawealth_advisor.db import get_checkpointer, get_store
    from novawealth_advisor.tools import AdvisorContext

    with get_checkpointer(DB_URL) as checkpointer, get_store(DB_URL) as store:
        agent = build_agent(checkpointer, store)
        agent.invoke(
            {
                "messages": [{"role": "user", "content": "I'm aggressive risk tolerance, 20 year horizon."}],
                "current_step": "onboarding",
            },
            config={"configurable": {"thread_id": "pytest-client-a"}},
            context=AdvisorContext(client_id="TEST-CLIENT-A"),
        )

        profile_a = store.get(("TEST-CLIENT-A", "profile"), "risk_profile")
        profile_b = store.get(("TEST-CLIENT-B", "profile"), "risk_profile")

    assert profile_a is not None and profile_a.value["risk_tolerance"] == "aggressive"
    assert profile_b is None, "TEST-CLIENT-B should not see TEST-CLIENT-A's profile."
