"""Thin, typed wrapper around the LangGraph SDK for the Nova Support service.

Every channel goes through these functions instead of hand-writing HTTP
calls, so the "which brand / which thread / did it fail" logic lives in one
place.

Two server concepts carry the whole design:

- **Assistant** = a graph + a saved config. One graph (`novagroup_support`)
  is deployed; we create **one assistant per brand**, each with its own
  `configurable.brand_id`. Callers then pick a brand by picking an
  assistant — they never send the brand config themselves.
- **Thread** = a persisted conversation. A run on a thread sees all the
  thread's previous messages (server-side checkpointer); a run with
  `thread_id=None` is stateless.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

from langgraph_sdk import get_sync_client
from langgraph_sdk.client import SyncLangGraphClient

GRAPH_ID = "novagroup_support"  # the key under "graphs" in langgraph.json
BRANDS = {"novatech": "NovaTech", "novastyle": "NovaStyle", "novahome": "NovaHome"}
_ASSISTANT_NAMESPACE = uuid.UUID("5d1f4a7e-0c1b-4c5e-9a4d-6e0b7f2a9c31")


class RunFailed(RuntimeError):
    """The server accepted the run but the graph raised while executing it."""


def connect(url: str) -> SyncLangGraphClient:
    """Return a synchronous SDK client for the server at `url`. ✅ PROVIDED."""
    return get_sync_client(url=url)


def assistant_id_for(brand_id: str) -> str:
    """Deterministic assistant id for a brand. ✅ PROVIDED.

    Same brand -> same UUID on every machine and every restart, so creating
    the assistants is idempotent and callers can compute the id without a
    lookup.
    """
    return str(uuid.uuid5(_ASSISTANT_NAMESPACE, f"nova-support/{brand_id}"))


def message_text(message: dict[str, Any]) -> str:
    """Extract the plain text of a serialized message. ✅ PROVIDED.

    `content` is either a string or (Anthropic models) a list of content
    blocks such as `{"type": "text", "text": "..."}`.
    """
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


def _user_input(text: str) -> dict[str, Any]:
    """The `input` payload for one user turn. ✅ PROVIDED."""
    return {"messages": [{"role": "user", "content": text}]}


def check_run_result(result: Any) -> dict[str, Any]:
    """Return `result` unchanged, or raise `RunFailed` if the run errored.

    `client.runs.wait(...)` does NOT raise when the graph fails: the HTTP
    call succeeds and the body is `{"__error__": {"error": ..., "message": ...}}`.
    """
    if isinstance(result, dict) and "__error__" in result:
        err = result["__error__"]
        raise RunFailed(f"{err.get('error')}: {err.get('message')}")
    return result


def ensure_brand_assistants(client: SyncLangGraphClient, graph_id: str = GRAPH_ID) -> dict[str, str]:
    """Create (idempotently) one assistant per brand; return `{brand_id: assistant_id}`."""
    ids: dict[str, str] = {}
    for brand_id, display_name in BRANDS.items():
        assistant = client.assistants.create(
            graph_id=graph_id,
            config={"configurable": {"brand_id": brand_id}},
            assistant_id=assistant_id_for(brand_id),
            # A second call with the same id returns the existing assistant
            # instead of failing with 409 — safe to run at every startup.
            if_exists="do_nothing",
            name=f"{display_name} Support",
            metadata={"brand_id": brand_id},
        )
        ids[brand_id] = assistant["assistant_id"]
    return ids


def ask(client: SyncLangGraphClient, brand_id: str, question: str) -> str:
    """One-shot, stateless question to a brand's assistant; return the answer text.

    ✅ PROVIDED — the reference example for `send` and `stream_answer`.
    """
    result = client.runs.wait(None, assistant_id_for(brand_id), input=_user_input(question))
    state = check_run_result(result)
    return message_text(state["messages"][-1])


def start_conversation(client: SyncLangGraphClient, brand_id: str) -> str:
    """Create a new thread tagged with its brand; return its `thread_id`."""
    thread = client.threads.create(metadata={"brand_id": brand_id})
    return thread["thread_id"]


def send(client: SyncLangGraphClient, thread_id: str, brand_id: str, text: str) -> str:
    """Send one user turn on an existing thread; return the assistant's reply text."""
    result = client.runs.wait(thread_id, assistant_id_for(brand_id), input=_user_input(text))
    state = check_run_result(result)
    return message_text(state["messages"][-1])


def history(client: SyncLangGraphClient, thread_id: str) -> list[tuple[str, str]]:
    """Return the thread's persisted messages as `(type, text)` pairs, oldest first."""
    state = client.threads.get_state(thread_id)
    messages = (state.get("values") or {}).get("messages", [])
    return [(m["type"], message_text(m)) for m in messages]


def stream_answer(client: SyncLangGraphClient, brand_id: str, question: str) -> Iterator[str]:
    """Stream the answer to a stateless question, yielding text fragments as they arrive."""
    for part in client.runs.stream(
        None,
        assistant_id_for(brand_id),
        input=_user_input(question),
        stream_mode="messages-tuple",
    ):
        if part.event == "error":
            raise RunFailed(f"{part.data.get('error')}: {part.data.get('message')}")
        if part.event != "messages":
            continue
        chunk, metadata = part.data
        # Only the model's own tokens — tool results are streamed too
        # (type "tool", node "tools") and are not part of the answer.
        if chunk.get("type") not in ("ai", "AIMessageChunk"):
            continue
        if metadata.get("langgraph_node") != "model":
            continue
        text = message_text(chunk)
        if text:
            yield text
