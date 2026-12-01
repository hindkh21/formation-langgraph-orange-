"""Shared test doubles — no API key, no network.

`ScriptedLLM` emits a fixed list of answer strings, one per call (cycling
on the last). `FakeJudge` overrides `with_structured_output` to hand back
scripted `RawJudgeScores`, so the loop / middleware / offline-eval tests
can drive the judge deterministically.
"""

from __future__ import annotations

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import PrivateAttr

from nova_review.schemas import CriterionScore, RawJudgeScores


class ScriptedLLM(BaseChatModel):
    """Returns `answers[i]` on the i-th call, then repeats the last one."""

    answers: list[str] = ["a scripted answer"]
    _i: int = PrivateAttr(default=0)

    @property
    def call_count(self) -> int:
        return self._i

    @property
    def _llm_type(self) -> str:
        return "scripted-llm"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self

    def _make(self) -> ChatResult:
        text = self.answers[min(self._i, len(self.answers) - 1)]
        self._i += 1
        msg = AIMessage(
            content=text,
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            response_metadata={"model_name": "scripted"},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return self._make()

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return self._make()


class FakeJudge(BaseChatModel):
    """`with_structured_output(RawJudgeScores)` returns a runnable that
    yields scripted criterion scores.

    `verdicts` is a list of `{criterion_name: score}` dicts, one per judge
    call (cycling on the last).
    """

    verdicts: list[dict] = [{"groundedness": 1.0, "completeness": 1.0, "policy_tone": 1.0}]
    _i: int = PrivateAttr(default=0)

    @property
    def call_count(self) -> int:
        return self._i

    @property
    def _llm_type(self) -> str:
        return "fake-judge"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="{}"))])

    def with_structured_output(self, schema, **kwargs):  # noqa: ANN001, ANN003
        def _run(_prompt) -> RawJudgeScores:
            spec = self.verdicts[min(self._i, len(self.verdicts) - 1)]
            self._i += 1
            return RawJudgeScores(
                scores=[CriterionScore(name=name, score=score, reason="scripted") for name, score in spec.items()]
            )

        return RunnableLambda(_run)


@pytest.fixture
def scripted_llm():
    return ScriptedLLM


@pytest.fixture
def fake_judge():
    return FakeJudge
