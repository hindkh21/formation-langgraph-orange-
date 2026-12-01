"""Tests for the explicit self-correcting graph (src/nova_review/loop.py).

Run: `PYTHONPATH=src pytest tests/test_loop.py -v`

Depends on `judge.py` being done too (the evaluate node calls `llm_judge`).
"""

from __future__ import annotations

import pytest

from nova_review.loop import MAX_REVISIONS, build_self_correcting_graph

from .conftest import FakeJudge, ScriptedLLM

Q = "What is the return window and how long does the refund take?"
CTX_HINT = ["Items may be returned within 30 days.", "Refunds land in 5 to 7 business days."]

BAD = "You have 60 days to return anything, no conditions."
GOOD = "You can return items within 30 days; refunds arrive in 5 to 7 business days."

FAIL = {"groundedness": 0.0, "completeness": 1.0, "policy_tone": 1.0}   # weighted 0.5 -> fail
PASS = {"groundedness": 1.0, "completeness": 1.0, "policy_tone": 1.0}   # weighted 1.0 -> pass


@pytest.mark.asyncio
async def test_bad_draft_is_revised_then_accepted():
    gen = ScriptedLLM(answers=[BAD, GOOD])          # first draft bad, revision good
    judge = FakeJudge(verdicts=[FAIL, PASS])        # reject draft 1, accept draft 2
    graph = build_self_correcting_graph(gen, judge)

    state = await graph.ainvoke({"question": Q, "context": CTX_HINT})

    assert state["iterations"] == 1                 # exactly one revision happened
    assert state["answer"] == GOOD
    assert state["verdict"].passed is True


@pytest.mark.asyncio
async def test_good_first_draft_needs_no_revision():
    gen = ScriptedLLM(answers=[GOOD])
    judge = FakeJudge(verdicts=[PASS])
    graph = build_self_correcting_graph(gen, judge)

    state = await graph.ainvoke({"question": Q, "context": CTX_HINT})

    assert state["iterations"] == 0
    assert state["answer"] == GOOD
    assert state["verdict"].passed is True


@pytest.mark.asyncio
async def test_loop_gives_up_after_max_revisions():
    gen = ScriptedLLM(answers=[BAD, BAD, BAD, BAD])
    judge = FakeJudge(verdicts=[FAIL])             # always rejects
    graph = build_self_correcting_graph(gen, judge)

    state = await graph.ainvoke({"question": Q, "context": CTX_HINT})

    assert state["iterations"] == MAX_REVISIONS     # stopped at the cap
    assert state["verdict"].passed is False         # shipped a known-imperfect answer


@pytest.mark.asyncio
async def test_revise_prompt_carries_the_feedback():
    # A generator that records what it was asked, so we can check the
    # judge's feedback actually reached the reviser.
    seen_prompts: list[str] = []

    class SpyLLM(ScriptedLLM):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(" ".join(str(m.content) for m in messages))
            return self._make()

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_prompts.append(" ".join(str(m.content) for m in messages))
            return self._make()

    gen = SpyLLM(answers=[BAD, GOOD])
    judge = FakeJudge(verdicts=[FAIL, PASS])
    graph = build_self_correcting_graph(gen, judge)
    await graph.ainvoke({"question": Q, "context": CTX_HINT})

    # The second prompt (the revise call) must include the judge's critique
    # and the previous answer.
    assert len(seen_prompts) == 2
    assert "groundedness" in seen_prompts[1]
    assert BAD in seen_prompts[1]
