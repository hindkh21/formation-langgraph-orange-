"""Shared test doubles.

Every test in this project runs with **no API key and no network** — the
levers are all deterministic control-flow, so a fake chat model is enough.
`CountingModel` records how many times it was actually invoked (that's how
the cache test proves a hit skipped the model) and attaches
`usage_metadata` + `response_metadata` so the cost tests have real numbers
to price.
"""

from __future__ import annotations

import asyncio
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


class CountingModel(BaseChatModel):
    """Minimal fake chat model for the middleware tests."""

    reply: str = "ok"
    model_name: str = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"
    input_tokens: int = 100
    output_tokens: int = 20
    delay: float = 0.0
    echo: bool = False  # when True, reply with "echo:<last human message>"

    _calls: int = PrivateAttr(default=0)

    @property
    def call_count(self) -> int:
        return self._calls

    @property
    def _llm_type(self) -> str:
        return "counting-fake"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003 - fake: ignore tool binding
        return self

    def _make_result(self, messages) -> ChatResult:
        self._calls += 1
        if self.echo:
            last = next(
                (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
                "",
            )
            content = f"echo:{last}"
        else:
            content = self.reply
        message = AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
            },
            response_metadata={"model_name": self.model_name},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.delay:
            time.sleep(self.delay)
        return self._make_result(messages)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.delay:
            await asyncio.sleep(self.delay)
        return self._make_result(messages)
