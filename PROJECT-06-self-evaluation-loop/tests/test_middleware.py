"""Tests for SelfCorrectionMiddleware (src/nova_review/middleware.py).

Run: `PYTHONPATH=src pytest tests/test_middleware.py -v`

The middleware runs the SAME loop as loop.py, but inside `create_agent`
via `after_model` + `jump_to: "model"`. Depends on `judge.py` being done.
"""

from __future__ import annotations

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware

from nova_review.middleware import SelfCorrectionMiddleware

from .conftest import FakeJudge, ScriptedLLM

Q = "What is the return window and how long does the refund take?"
BAD = "You have 60 days, no conditions."
GOOD = "You can return items within 30 days; refunds arrive in 5 to 7 business days."

FAIL = {"groundedness": 0.0, "completeness": 1.0, "policy_tone": 1.0}
PASS = {"groundedness": 1.0, "completeness": 1.0, "policy_tone": 1.0}


def _agent(answers, verdicts, max_revisions=2):
    gen = ScriptedLLM(answers=answers)
    judge = FakeJudge(verdicts=verdicts)
    mw = SelfCorrectionMiddleware(judge, max_revisions=max_revisions)
    return create_agent(model=gen, tools=[], middleware=[mw]), gen, mw


def test_is_agent_middleware():
    assert isinstance(SelfCorrectionMiddleware(FakeJudge()), AgentMiddleware)
    assert SelfCorrectionMiddleware(FakeJudge()).state_schema is not None


def test_failing_answer_triggers_one_revision():
    agent, gen, mw = _agent([BAD, GOOD], [FAIL, PASS])
    result = agent.invoke({"messages": [{"role": "user", "content": Q}]})

    assert result["messages"][-1].content == GOOD
    assert result.get("revisions") == 1
    assert gen.call_count == 2                 # initial draft + 1 revision
    assert [a for a, _ in mw.reviews] == [BAD, GOOD]


def test_good_answer_is_left_alone():
    agent, gen, mw = _agent([GOOD], [PASS])
    result = agent.invoke({"messages": [{"role": "user", "content": Q}]})

    assert result["messages"][-1].content == GOOD
    assert result.get("revisions", 0) == 0
    assert gen.call_count == 1


def test_stops_at_max_revisions():
    agent, gen, mw = _agent([BAD, BAD, BAD, BAD, BAD], [FAIL], max_revisions=2)
    result = agent.invoke({"messages": [{"role": "user", "content": Q}]})

    assert result.get("revisions") == 2
    assert gen.call_count == 3                 # 1 + 2 revisions, then accepted as-is
    assert len(mw.reviews) == 3


def test_feedback_is_injected_before_the_retry():
    agent, gen, mw = _agent([BAD, GOOD], [FAIL, PASS])
    result = agent.invoke({"messages": [{"role": "user", "content": Q}]})

    # A human-role critique message was inserted between the bad draft and
    # the good one.
    contents = [m.content for m in result["messages"]]
    assert any("did not pass review" in c for c in contents)
