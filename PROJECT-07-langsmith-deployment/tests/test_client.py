"""Step 3 — the SDK client (`nova_client/client.py`), against a fake server."""

from __future__ import annotations

import pytest

from nova_client.client import (
    BRANDS,
    GRAPH_ID,
    RunFailed,
    ask,
    assistant_id_for,
    check_run_result,
    ensure_brand_assistants,
    history,
    send,
    start_conversation,
    stream_answer,
)


# --- check_run_result ---------------------------------------------------------


def test_check_run_result_passes_a_good_state_through():
    state = {"messages": [{"type": "ai", "content": "hi"}]}
    assert check_run_result(state) is state


def test_check_run_result_raises_on_server_side_error():
    with pytest.raises(RunFailed, match="Unknown brand"):
        check_run_result({"__error__": {"error": "ValueError", "message": "Unknown brand 'x'"}})


# --- ensure_brand_assistants ----------------------------------------------------


def test_creates_one_assistant_per_brand(fake_client):
    ids = ensure_brand_assistants(fake_client)
    assert ids == {b: assistant_id_for(b) for b in BRANDS}
    assert len(fake_client.assistants_store) == 3


def test_each_assistant_carries_its_brand_config(fake_client):
    ensure_brand_assistants(fake_client)
    for brand_id in BRANDS:
        assistant = fake_client.assistants_store[assistant_id_for(brand_id)]
        assert assistant["graph_id"] == GRAPH_ID
        assert assistant["config"] == {"configurable": {"brand_id": brand_id}}
        assert assistant["name"], "give each assistant a readable name (visible in Studio)"


def test_ensure_brand_assistants_is_idempotent(fake_client):
    first = ensure_brand_assistants(fake_client)
    second = ensure_brand_assistants(fake_client)  # e.g. every app restart
    assert first == second
    assert len(fake_client.assistants_store) == 3


# --- ask (stateless) --------------------------------------------------------------


def test_ask_targets_the_brand_assistant_statelessly(ready_client):
    answer = ask(ready_client, "novastyle", "Can I return NG-2001?")
    call = ready_client.runs.wait_calls[-1]
    assert call["thread_id"] is None, "a one-shot question is a stateless run (thread_id=None)"
    assert call["assistant_id"] == assistant_id_for("novastyle")
    assert answer.startswith("[novastyle]"), "return the text of the LAST message"
    assert ready_client.threads_store == {}, "ask() must not create threads"


def test_ask_does_not_resend_the_brand_config(ready_client):
    ask(ready_client, "novahome", "hello")
    assert not ready_client.runs.wait_calls[-1]["config"], (
        "the brand lives on the assistant — don't pass config on every call"
    )


def test_ask_raises_when_the_run_fails(ready_client):
    ready_client.fail_with = "Bedrock AccessDeniedException"
    with pytest.raises(RunFailed, match="AccessDenied"):
        ask(ready_client, "novatech", "hello")


# --- threads ----------------------------------------------------------------------


def test_start_conversation_creates_a_tagged_thread(ready_client):
    thread_id = start_conversation(ready_client, "novahome")
    assert thread_id in ready_client.threads_store
    assert ready_client.threads.create_calls[-1]["metadata"] == {"brand_id": "novahome"}


def test_send_keeps_context_across_turns(ready_client):
    thread_id = start_conversation(ready_client, "novahome")
    send(ready_client, thread_id, "novahome", "My order is NG-3001.")
    reply = send(ready_client, thread_id, "novahome", "Which order did I mention?")
    assert "NG-3001" in reply, "the second turn must see the first one (same thread_id)"
    assert all(c["thread_id"] == thread_id for c in ready_client.runs.wait_calls)


def test_send_raises_when_the_run_fails(ready_client):
    thread_id = start_conversation(ready_client, "novatech")
    ready_client.fail_with = "boom"
    with pytest.raises(RunFailed):
        send(ready_client, thread_id, "novatech", "hello")


def test_history_returns_type_and_text_pairs(ready_client):
    thread_id = start_conversation(ready_client, "novatech")
    send(ready_client, thread_id, "novatech", "Is NG-1001 under warranty?")
    turns = history(ready_client, thread_id)
    assert [t for t, _ in turns] == ["human", "ai", "tool", "ai"]
    assert turns[0] == ("human", "Is NG-1001 under warranty?")
    assert all(isinstance(text, str) for _, text in turns), "flatten content blocks to plain text"


def test_history_of_a_new_thread_is_empty(ready_client):
    assert history(ready_client, start_conversation(ready_client, "novatech")) == []


# --- streaming --------------------------------------------------------------------


def test_stream_answer_yields_only_model_tokens(ready_client):
    fragments = list(stream_answer(ready_client, "novahome", "When can you deliver NG-3001?"))
    assert fragments == ["Hello ", "from ", "novahome"], (
        "keep only AI chunks from the model node, as text; skip tool messages and empty chunks"
    )
    call = ready_client.runs.stream_calls[-1]
    assert call["thread_id"] is None
    assert call["assistant_id"] == assistant_id_for("novahome")
    assert call["stream_mode"] in ("messages-tuple", ["messages-tuple"]), "stream LLM tokens, not full states"


def test_stream_answer_raises_on_error_event(ready_client):
    ready_client.fail_with = "boom"
    with pytest.raises(RunFailed, match="boom"):
        list(stream_answer(ready_client, "novatech", "hello"))
