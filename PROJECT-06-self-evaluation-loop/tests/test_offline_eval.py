"""Tests for the offline batch evaluator (src/nova_review/offline_eval.py).

Run: `PYTHONPATH=src pytest tests/test_offline_eval.py -v`
Depends on `judge.py` being done.
"""

from __future__ import annotations

import pytest

from nova_review.offline_eval import evaluate_dataset
from nova_review.schemas import EvalExample, EvalReport

from .conftest import FakeJudge

EXAMPLES = [
    EvalExample(id="E1", question="return window?", context=["30 days"]),
    EvalExample(id="E2", question="ship to canada?", context=["EU only"]),
    EvalExample(id="E3", question="warranty length?", context=["2 years"]),
    EvalExample(id="E4", question="password reset?", context=["forgot password link, 60 min"]),
]

PASS = {"groundedness": 1.0, "completeness": 1.0, "policy_tone": 1.0}
FAIL = {"groundedness": 0.0, "completeness": 0.5, "policy_tone": 1.0}


@pytest.mark.asyncio
async def test_report_aggregates_pass_rate_and_criteria():
    # 3 pass, 1 fail
    judge = FakeJudge(verdicts=[PASS, PASS, FAIL, PASS])

    async def answer_fn(example):
        return f"answer for {example.id}"

    report = await evaluate_dataset(answer_fn, EXAMPLES, judge)

    assert isinstance(report, EvalReport)
    assert report.n == 4
    assert report.pass_rate == 0.75
    assert abs(report.per_criterion_mean["groundedness"] - 0.75) < 1e-9   # 1,1,0,1
    assert abs(report.per_criterion_mean["completeness"] - 0.875) < 1e-9  # 1,1,.5,1
    assert report.per_criterion_mean["policy_tone"] == 1.0
    assert [f.example_id for f in report.failures] == ["E3"]


@pytest.mark.asyncio
async def test_accepts_a_sync_answer_fn():
    judge = FakeJudge(verdicts=[PASS])
    report = await evaluate_dataset(lambda ex: "sync answer", EXAMPLES[:1], judge)
    assert report.n == 1
    assert report.pass_rate == 1.0


@pytest.mark.asyncio
async def test_empty_dataset_is_safe():
    report = await evaluate_dataset(lambda ex: "x", [], FakeJudge())
    assert report.n == 0
    assert report.pass_rate == 0.0
    assert report.mean_overall == 0.0
