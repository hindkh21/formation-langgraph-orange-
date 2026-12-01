"""A local trace collector — ✅ PROVIDED, working. Read this first.

The workshop is "debug from the traces". The real traces live in LangSmith
(set the env vars in `my_key.env` and open https://smith.langchain.com).
But you don't need an account to do this project: `SpanCollector` is a
LangChain callback handler that records the same tree — which node ran, in
what order, with which tags/metadata, what each tool returned, what each
model call *saw as input*, and where it errored.

`run_traced(graph, "message")` attaches a fresh collector, runs the graph
(async), and hands you back `(result, collector)`. `summarize_trace(collector)`
prints it. That printout **is** your trace for this project — every
incident can be cracked by reading it.

When `LANGSMITH_TRACING=true` is set, the same run is *also* sent to
LangSmith; the collector and LangSmith are not mutually exclusive.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langgraph.errors import GraphRecursionError


@dataclass
class Span:
    """One node / model / tool call in the trace."""

    kind: str  # "graph" | "node" | "chat_model" | "tool"
    name: str
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    inputs: Any = None
    output: Any = None
    error: str | None = None

    @property
    def brand(self) -> str | None:
        for tag in self.tags:
            if tag.startswith("brand:"):
                return tag.split(":", 1)[1]
        return self.metadata.get("brand")

    @property
    def intent(self) -> str | None:
        for tag in self.tags:
            if tag.startswith("intent:"):
                return tag.split(":", 1)[1]
        return self.metadata.get("intent")


def _flatten_messages(messages: list[list[BaseMessage]]) -> list[tuple[str, str]]:
    """`on_chat_model_start` hands us `list[list[BaseMessage]]` (one inner
    list per generation). Flatten the first to `(role, text)` pairs."""
    if not messages:
        return []
    inner = messages[0]
    out: list[tuple[str, str]] = []
    for m in inner:
        text = m.content if isinstance(m.content, str) else str(m.content)
        out.append((m.type, text))
    return out


class SpanCollector(BaseCallbackHandler):
    """Records a flat, ordered list of spans for one graph run."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._by_run: dict[Any, Span] = {}
        self.root: Span | None = None

    # -- graph / node chains ------------------------------------------------
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        md = dict(metadata or {})
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        node = md.get("langgraph_node")

        if parent_run_id is None:
            span = Span(kind="graph", name=name, tags=list(tags or []), metadata=md, inputs=inputs)
            self.root = span
        elif node and name == node:
            span = Span(kind="node", name=node, tags=list(tags or []), metadata=md, inputs=inputs)
        else:
            return  # internal RunnableSequence wrapper — not interesting

        self.spans.append(span)
        self._by_run[run_id] = span

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        span = self._by_run.get(run_id)
        if span is not None:
            span.output = outputs

    def on_chain_error(self, error, *, run_id, **kwargs):
        span = self._by_run.get(run_id)
        if span is not None:
            span.error = f"{type(error).__name__}: {error}"
        else:
            self.spans.append(Span(kind="node", name="<unknown>", error=f"{type(error).__name__}: {error}"))

    # -- chat model calls ------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        span = Span(
            kind="chat_model",
            name=(serialized or {}).get("name", "chat_model"),
            tags=list(tags or []),
            metadata=dict(metadata or {}),
            inputs=_flatten_messages(messages),
        )
        self.spans.append(span)
        self._by_run[run_id] = span

    def on_llm_end(self, response, *, run_id, **kwargs):
        span = self._by_run.get(run_id)
        if span is None:
            return
        try:
            gen = response.generations[0][0]
            span.output = getattr(gen.message, "content", None)
            usage = getattr(gen.message, "usage_metadata", None)
            if usage:
                span.metadata = {**span.metadata, "usage": dict(usage)}
        except (AttributeError, IndexError):
            pass

    def on_llm_error(self, error, *, run_id, **kwargs):
        span = self._by_run.get(run_id)
        if span is not None:
            span.error = f"{type(error).__name__}: {error}"

    # -- tool calls ------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, tags=None, metadata=None, inputs=None, **kwargs):
        span = Span(
            kind="tool",
            name=(serialized or {}).get("name", "tool"),
            tags=list(tags or []),
            metadata=dict(metadata or {}),
            inputs=inputs if inputs is not None else input_str,
        )
        self.spans.append(span)
        self._by_run[run_id] = span

    def on_tool_end(self, output, *, run_id, **kwargs):
        span = self._by_run.get(run_id)
        if span is not None:
            span.output = getattr(output, "content", output)

    def on_tool_error(self, error, *, run_id, **kwargs):
        span = self._by_run.get(run_id)
        if span is not None:
            span.error = f"{type(error).__name__}: {error}"

    # -- convenience views (use these in your debugging / tests) ----------
    @property
    def nodes_visited(self) -> list[str]:
        return [s.name for s in self.spans if s.kind == "node"]

    @property
    def chat_model_calls(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "chat_model"]

    @property
    def errors(self) -> list[Span]:
        """Run-level failures — a node, the model, or the graph itself blew
        up. A tool that raised and was then retried/handled is NOT in here
        (see `tool_errors` for those)."""
        return [s for s in self.spans if s.error and s.kind in ("graph", "node", "chat_model")]

    @property
    def tool_errors(self) -> list[Span]:
        """Tool spans that raised — may or may not have been handled upstream."""
        return [s for s in self.spans if s.error and s.kind == "tool"]

    def tool_calls(self, name: str | None = None) -> list[Span]:
        return [s for s in self.spans if s.kind == "tool" and (name is None or s.name == name)]


def summarize_trace(collector: SpanCollector) -> str:
    """Human-readable dump of a collected trace — your offline LangSmith."""
    lines: list[str] = []
    root = collector.root
    if root is not None:
        lines.append(f"RUN  {root.name}")
        lines.append(f"     tags={root.tags or '[]'}  metadata={ {k: v for k, v in root.metadata.items() if not k.startswith('langgraph_')} }")
        if root.error:
            lines.append(f"     !! {root.error}")
    lines.append("-" * 72)
    for s in collector.spans:
        if s is root:
            continue
        if s.kind == "node":
            lines.append(f"• node  {s.name}")
        elif s.kind == "chat_model":
            msgs = s.inputs or []
            lines.append(f"    ↳ model {s.name}  ({len(msgs)} msg in)")
            for role, text in msgs:
                lines.append(f"        [{role}] {text[:80]}")
            if s.output:
                lines.append(f"      → {str(s.output)[:80]}")
        elif s.kind == "tool":
            lines.append(f"    ↳ tool  {s.name}  in={str(s.inputs)[:60]}")
            if s.error:
                lines.append(f"      !! {s.error}")
            else:
                lines.append(f"      → {str(s.output)[:80]}")
        if s.error and s.kind != "tool":
            lines.append(f"      !! {s.error}")
    if collector.errors or collector.tool_errors:
        lines.append("-" * 72)
        if collector.errors:
            lines.append(f"RUN ERRORS: {[e.error for e in collector.errors]}")
        if collector.tool_errors:
            lines.append(f"TOOL ERRORS (may have been handled upstream): {[e.error for e in collector.tool_errors]}")
    return "\n".join(lines)


def langsmith_status() -> str:
    """One-line summary of whether runs will also go to LangSmith."""
    on = os.environ.get("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes"}
    key = "set" if os.environ.get("LANGSMITH_API_KEY") else "MISSING"
    agent = os.environ.get("LANGSMITH_AGENT_ID", "MISSING")
    env = os.environ.get("LANGSMITH_AGENT_ENVIRONMENT", "MISSING")
    status = f"LangSmith tracing: {'ON' if on else 'off'} | API key: {key} | agent: {agent} | environment: {env}"
    if os.environ.get("LANGSMITH_PROJECT") or os.environ.get("LANGCHAIN_PROJECT"):
        # A project next to the agent variables makes LangSmith drop the traces.
        status += "\n⚠️ LANGSMITH_PROJECT is set: remove it, it conflicts with the agent variables"
    return status


async def run_traced(graph, user_message: str, *, config: dict | None = None, recursion_limit: int = 25):
    """Run `graph` on one user message with a fresh `SpanCollector` attached.

    Returns `(result, collector)`. On `GraphRecursionError` or any other
    exception the error is recorded on the collector and `result` is
    `None` — so callers (and tests) never need a try/except; they inspect
    `collector.errors`.
    """
    collector = SpanCollector()
    merged: dict[str, Any] = {"recursion_limit": recursion_limit, "callbacks": [collector]}
    for k, v in (config or {}).items():
        if k == "callbacks":
            merged["callbacks"] = [*merged["callbacks"], *v]
        else:
            merged[k] = v

    try:
        result = await graph.ainvoke({"messages": [{"role": "user", "content": user_message}]}, merged)
        return result, collector
    except GraphRecursionError as exc:
        if collector.root is not None:
            collector.root.error = f"{type(exc).__name__}: {exc}"
        else:
            collector.spans.append(Span(kind="graph", name="run", error=f"{type(exc).__name__}: {exc}"))
        return None, collector
    except Exception as exc:  # noqa: BLE001 - a production trace shows the failure, it doesn't hide it
        if collector.root is not None:
            collector.root.error = f"{type(exc).__name__}: {exc}"
        else:
            collector.spans.append(Span(kind="graph", name="run", error=f"{type(exc).__name__}: {exc}"))
        return None, collector
