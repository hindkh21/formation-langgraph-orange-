"""Tests for the LangSmith evaluation path (src/nova_review/langsmith_eval.py).

Run: `PYTHONPATH=src pytest tests/test_langsmith_eval.py -v`

The evaluator function is checked OFFLINE with fake `run` / `example`
objects — no account needed. The full `run_langsmith_eval` round-trip runs
only when `LANGSMITH_API_KEY` is set (otherwise it's skipped, not failed).
"""

from __future__ import annotations

import os
import types

import pytest

from nova_review.langsmith_eval import make_groundedness_evaluator
from nova_review.schemas import EvalExample

from .conftest import FakeJudge

PASS = {"groundedness": 1.0, "completeness": 1.0, "policy_tone": 1.0}
UNGROUNDED = {"groundedness": 0.1, "completeness": 1.0, "policy_tone": 1.0}


def _fake_run(answer: str):
    return types.SimpleNamespace(outputs={"answer": answer})


def _fake_example(question: str, context: list[str]):
    return types.SimpleNamespace(inputs={"question": question, "context": context})


class TestGroundednessEvaluator:
    def test_returns_langsmith_feedback_dict(self):
        evaluator = make_groundedness_evaluator(FakeJudge(verdicts=[PASS]))
        result = evaluator(_fake_run("30 days."), _fake_example("return window?", ["30 days"]))
        assert result["key"] == "groundedness"
        assert result["score"] == 1.0
        assert isinstance(result["comment"], str)

    def test_scores_an_ungrounded_answer_low(self):
        evaluator = make_groundedness_evaluator(FakeJudge(verdicts=[UNGROUNDED]))
        result = evaluator(_fake_run("You have 60 days."), _fake_example("return window?", ["30 days"]))
        assert result["score"] == pytest.approx(0.1)


@pytest.mark.skipif(not os.environ.get("LANGSMITH_API_KEY"), reason="needs a live LANGSMITH_API_KEY")
def test_live_langsmith_round_trip():
    from langchain.chat_models import init_chat_model

    from nova_review.langsmith_eval import run_langsmith_eval

    examples = [
        EvalExample(id="LS1", question="What's your return window?", context=["Items may be returned within 30 days of delivery for a full refund."]),
        EvalExample(id="LS2", question="Do you ship to Canada?", context=["NovaGroup currently ships only within the European Union."]),
    ]
    model = init_chat_model("bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0")
    results = run_langsmith_eval(model, model, examples, experiment_prefix="nova-selfcorrect-test")
    # `evaluate()` returns an iterable of per-example results.
    rows = list(results)
    assert len(rows) == 2
