"""Live checks against a RUNNING server — skipped when none answers.

    langgraph dev --allow-blocking          # in src/, other terminal
    python -m pytest ../tests/test_live.py -v
    NOVA_SERVER_URL=http://127.0.0.1:8124 python -m pytest ../tests/test_live.py -v   # langgraph up

Needs AWS Bedrock access (real model calls).
"""

from __future__ import annotations

import os

import pytest
import requests

from nova_client.client import connect, ensure_brand_assistants, send, start_conversation
from nova_client.smoke import run_smoke

SERVER_URL = os.environ.get("NOVA_SERVER_URL", "http://127.0.0.1:2024")


def _server_up() -> bool:
    try:
        return requests.get(f"{SERVER_URL}/ok", timeout=2).ok
    except requests.RequestException:
        return False


pytestmark = pytest.mark.skipif(not _server_up(), reason=f"no LangGraph server at {SERVER_URL}")


@pytest.fixture(scope="module")
def live_client():
    client = connect(SERVER_URL)
    ensure_brand_assistants(client)
    return client


def test_smoke_suite_passes_live(live_client):
    results = run_smoke(live_client)
    failures = {r.case.name: r.error for r in results if not r.passed}
    assert not failures, failures


def test_conversation_memory_live(live_client):
    thread_id = start_conversation(live_client, "novahome")
    send(live_client, thread_id, "novahome", "Hi! My order number is NG-3001.")
    reply = send(live_client, thread_id, "novahome", "Remind me: which order number did I give you?")
    assert "NG-3001" in reply
