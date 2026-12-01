"""Tests for lever 4 — parallel fan-out (src/nova_tokenops/parallel.py).

Run with: `pytest tests/test_parallel.py -v`

No API key. The fake model sleeps `delay` seconds per call, so the
sequential path takes ~N x delay and the parallel path takes ~1 x delay —
that gap is what the timing test checks, with a generous margin.
"""

from __future__ import annotations

import time

import pytest

from nova_tokenops.parallel import (
    answer_parallel,
    answer_sequential,
    split_question,
)

from .conftest import CountingModel

COMPOUND = "What is your return policy, how long is delivery, and do you ship to Canada?"


class TestSplitQuestion:
    """Provided splitter — should pass immediately."""

    def test_splits_on_connectors(self):
        parts = split_question(COMPOUND)
        assert len(parts) == 3
        assert "return policy" in parts[0]

    def test_single_question_stays_whole(self):
        assert split_question("Where is my order") == ["Where is my order"]

    def test_drops_tiny_fragments(self):
        # "ok" is one word -> not a sub-question.
        assert split_question("ok and where is my parcel exactly") == ["where is my parcel exactly"]


@pytest.mark.asyncio
class TestFanOut:
    async def test_parallel_matches_sequential_content(self):
        model = CountingModel(echo=True)
        seq = await answer_sequential(COMPOUND, model)
        par = await answer_parallel(COMPOUND, model)
        assert par.sub_questions == seq.sub_questions
        assert par.answers == seq.answers
        assert par.merged == seq.merged

    async def test_parallel_is_faster(self):
        subs = split_question(COMPOUND)
        assert len(subs) >= 3

        seq_model = CountingModel(echo=True, delay=0.1)
        start = time.perf_counter()
        await answer_sequential(COMPOUND, seq_model)
        sequential_s = time.perf_counter() - start

        par_model = CountingModel(echo=True, delay=0.1)
        start = time.perf_counter()
        await answer_parallel(COMPOUND, par_model)
        parallel_s = time.perf_counter() - start

        # Sequential is ~3 x 0.1s; parallel is ~0.1s. Margin is wide on
        # purpose so this doesn't flake on a busy CI box.
        assert parallel_s < sequential_s
        assert parallel_s < sequential_s * 0.6

    async def test_every_sub_question_hits_the_model(self):
        model = CountingModel(echo=True)
        await answer_parallel(COMPOUND, model)
        assert model.call_count == len(split_question(COMPOUND))
