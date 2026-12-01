"""Tests for the LLM-as-a-judge (src/nova_review/judge.py).

Run: `PYTHONPATH=src pytest tests/test_judge.py -v`
No API key: the judge model is a `FakeJudge` returning scripted scores.
"""

from __future__ import annotations

from nova_review.judge import llm_judge
from nova_review.rubric import PASS_THRESHOLD
from nova_review.schemas import JudgeVerdict

from .conftest import FakeJudge

Q = "What is the return window?"
A = "You can return items within 30 days."
CTX = ["Items may be returned within 30 days of delivery for a full refund."]


def test_all_high_scores_pass():
    judge = FakeJudge(verdicts=[{"groundedness": 1.0, "completeness": 1.0, "policy_tone": 1.0}])
    verdict = llm_judge(Q, A, CTX, judge)
    assert isinstance(verdict, JudgeVerdict)
    assert verdict.passed is True
    assert verdict.overall_score >= PASS_THRESHOLD
    assert {c.name for c in verdict.criteria} == {"groundedness", "completeness", "policy_tone"}


def test_ungrounded_answer_fails_on_weighted_score():
    # groundedness is weight 0.5 -> 0*0.5 + 1*0.3 + 1*0.2 = 0.5, below 0.75
    judge = FakeJudge(verdicts=[{"groundedness": 0.0, "completeness": 1.0, "policy_tone": 1.0}])
    verdict = llm_judge(Q, A, CTX, judge)
    assert verdict.passed is False
    assert abs(verdict.overall_score - 0.5) < 1e-9
    assert "groundedness" in verdict.feedback


def test_feedback_is_empty_of_blockers_when_clean():
    judge = FakeJudge(verdicts=[{"groundedness": 0.9, "completeness": 0.9, "policy_tone": 0.9}])
    verdict = llm_judge(Q, A, CTX, judge)
    assert verdict.passed is True
    assert "groundedness" not in verdict.feedback  # summarize_failures found nothing to flag


def test_criterion_accessor():
    judge = FakeJudge(verdicts=[{"groundedness": 0.2, "completeness": 0.8, "policy_tone": 1.0}])
    verdict = llm_judge(Q, A, CTX, judge)
    assert verdict.criterion("groundedness") == 0.2
    assert verdict.criterion("does_not_exist") == 0.0
