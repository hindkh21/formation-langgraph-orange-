"""Shared test doubles — no API key, no network, no LangSmith account.

`FakeLLM` is a fixed-reply chat model (the tech specialist calls a model;
the incident-4 test asserts on what that model *received*, not on what it
said, so a constant reply is fine).

`always_failing_diagnostic` / `always_ok_diagnostic` stub
`nova_triage.tools._diagnostic_call` so the flaky diagnostic service
becomes deterministic for a test.
"""

from __future__ import annotations

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


class FakeLLM(BaseChatModel):
    reply: str = "Our systems look healthy on our side."
    _calls: int = PrivateAttr(default=0)

    @property
    def call_count(self) -> int:
        return self._calls

    @property
    def _llm_type(self) -> str:
        return "fake-triage"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self

    def _make(self) -> ChatResult:
        self._calls += 1
        message = AIMessage(
            content=self.reply,
            usage_metadata={"input_tokens": 40, "output_tokens": 12, "total_tokens": 52},
            response_metadata={"model_name": "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return self._make()

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return self._make()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def graph(fake_llm):
    """The triage graph wired with the fake model."""
    from nova_triage.graph import build_graph

    return build_graph(model=fake_llm)


@pytest.fixture
def always_failing_diagnostic(monkeypatch):
    def _fail(component: str) -> str:
        raise ConnectionError(f"diagnostic service unreachable for {component!r}")

    monkeypatch.setattr("nova_triage.tools._diagnostic_call", _fail)


@pytest.fixture
def always_ok_diagnostic(monkeypatch):
    monkeypatch.setattr(
        "nova_triage.tools._diagnostic_call",
        lambda component: f"{component}: all checks passed",
    )
