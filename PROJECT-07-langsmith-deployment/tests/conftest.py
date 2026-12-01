"""Shared test doubles — no server, no AWS, no network.

`FakeLangGraphClient` mimics the slice of `langgraph_sdk`'s sync client the
project uses (`assistants.create`, `threads.create/get_state`,
`runs.wait/stream`), with the **same quirks as the real server**, checked
against `langgraph dev`:

- `runs.wait` on a failing graph returns `{"__error__": {...}}` instead of
  raising;
- `runs.stream` yields `metadata`, then `messages` parts whose `data` is
  `[message_chunk, metadata]`, and tool messages are streamed too;
- an unknown `assistant_id` raises (the server answers 404).

The fake "graph" answers with the brand's own tool, so a test can tell
which brand config actually reached the run.
"""

from __future__ import annotations

import os
import re
import uuid
from collections import namedtuple

import pytest

os.environ.setdefault("AWS_DEFAULT_REGION", "eu-west-1")

StreamPart = namedtuple("StreamPart", ["event", "data"])

BRAND_TOOL = {
    "novatech": "check_warranty_status",
    "novastyle": "suggest_return_options",
    "novahome": "get_delivery_slot",
}


class AssistantNotFound(Exception):
    """Stands in for the SDK's httpx 404 error."""


class _Assistants:
    def __init__(self, store):
        self.store = store
        self.create_calls = []

    def create(self, graph_id, config=None, *, context=None, metadata=None,
               assistant_id=None, if_exists=None, name=None, description=None, **kw):
        self.create_calls.append(dict(graph_id=graph_id, config=config, metadata=metadata,
                                      assistant_id=assistant_id, if_exists=if_exists, name=name))
        assistant_id = assistant_id or str(uuid.uuid4())
        if assistant_id in self.store:
            if if_exists == "do_nothing":
                return self.store[assistant_id]
            raise RuntimeError("409 Conflict: assistant already exists")
        self.store[assistant_id] = {
            "assistant_id": assistant_id, "graph_id": graph_id, "name": name,
            "config": config or {}, "metadata": metadata or {},
        }
        return self.store[assistant_id]


class _Threads:
    def __init__(self, threads):
        self.threads = threads
        self.create_calls = []

    def create(self, *, metadata=None, thread_id=None, **kw):
        self.create_calls.append(dict(metadata=metadata))
        thread_id = thread_id or str(uuid.uuid4())
        self.threads[thread_id] = {"metadata": metadata or {}, "messages": []}
        return {"thread_id": thread_id, "metadata": metadata or {}, "values": None}

    def get_state(self, thread_id, **kw):
        return {"values": {"messages": list(self.threads[thread_id]["messages"])}, "next": []}


class _Runs:
    def __init__(self, fake):
        self.fake = fake
        self.wait_calls = []
        self.stream_calls = []

    def _brand(self, assistant_id, config):
        if assistant_id not in self.fake.assistants_store:
            raise AssistantNotFound(f"404 Not Found: assistant {assistant_id}")
        merged = dict(self.fake.assistants_store[assistant_id]["config"].get("configurable", {}))
        merged.update((config or {}).get("configurable", {}))
        return merged.get("brand_id", "novatech")

    def _turn(self, brand_id, history, text):
        if brand_id not in BRAND_TOOL or self.fake.fail_with:
            return None, self.fake.fail_with or f"Unknown brand_id {brand_id!r}"
        tool = BRAND_TOOL[brand_id]
        new = [{"type": "human", "content": text}]
        order = re.search(r"NG-\d{4}", text)
        if order:
            new += [
                {"type": "ai", "content": "", "tool_calls": [{"name": tool, "args": {"order_id": order.group()}, "id": "c1"}]},
                {"type": "tool", "content": f"{tool} result for {order.group()}", "tool_calls": []},
            ]
        seen = [m["content"] for m in history + new if m["type"] == "human"]
        new.append({"type": "ai", "content": [{"type": "text", "text": f"[{brand_id}] answer to {seen}"}], "tool_calls": []})
        return new, None

    def wait(self, thread_id, assistant_id, *, input=None, config=None, **kw):
        self.wait_calls.append(dict(thread_id=thread_id, assistant_id=assistant_id, input=input, config=config))
        brand_id = self._brand(assistant_id, config)
        history = self.fake.threads_store[thread_id]["messages"] if thread_id else []
        new, error = self._turn(brand_id, history, input["messages"][-1]["content"])
        if error:
            return {"__error__": {"error": "ValueError", "message": error}}
        if thread_id:
            history.extend(new)
            return {"messages": list(history)}
        return {"messages": new}

    def stream(self, thread_id, assistant_id, *, input=None, config=None, stream_mode="values", **kw):
        self.stream_calls.append(dict(thread_id=thread_id, assistant_id=assistant_id,
                                      input=input, config=config, stream_mode=stream_mode))
        brand_id = self._brand(assistant_id, config)
        yield StreamPart("metadata", {"run_id": "run-1", "attempt": 1})
        new, error = self._turn(brand_id, [], input["messages"][-1]["content"])
        if error:
            yield StreamPart("error", {"error": "ValueError", "message": error})
            return
        tool_msg = next((m for m in new if m["type"] == "tool"), None)
        if tool_msg:
            yield StreamPart("messages", [{"type": "tool", "content": tool_msg["content"]},
                                          {"langgraph_node": "tools"}])
        for token in ["Hello ", "from ", brand_id]:
            yield StreamPart("messages", [{"type": "AIMessageChunk", "content": [{"type": "text", "text": token}]},
                                          {"langgraph_node": "model"}])
        yield StreamPart("messages", [{"type": "AIMessageChunk", "content": ""},
                                      {"langgraph_node": "model"}])


class FakeLangGraphClient:
    def __init__(self):
        self.assistants_store = {}
        self.threads_store = {}
        self.fail_with = None  # set to a message to make every run fail
        self.assistants = _Assistants(self.assistants_store)
        self.threads = _Threads(self.threads_store)
        self.runs = _Runs(self)


@pytest.fixture
def fake_client():
    return FakeLangGraphClient()


@pytest.fixture
def ready_client(fake_client):
    """A fake client on which the three brand assistants already exist.

    Seeded directly (not via your `ensure_brand_assistants`), so the
    `ask` / `send` / `stream_answer` tests don't depend on it.
    """
    from nova_client.client import assistant_id_for

    for brand_id in BRAND_TOOL:
        aid = assistant_id_for(brand_id)
        fake_client.assistants_store[aid] = {
            "assistant_id": aid, "graph_id": "novagroup_support", "name": brand_id,
            "config": {"configurable": {"brand_id": brand_id}}, "metadata": {"brand_id": brand_id},
        }
    return fake_client
