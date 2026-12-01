"""Tests for building an eval dataset from prod logs (src/nova_review/dataset.py).

Run: `PYTHONPATH=src pytest tests/test_dataset.py -v`  (fully offline)
"""

from __future__ import annotations

from nova_review.dataset import examples_from_logs, is_answerable, load_logs
from nova_review.schemas import EvalExample

ROWS = [
    {"id": "R1", "brand": "novatech", "question": "How long is the return window and refund time?",
     "answer": "30 days to return; 5-7 business days for the refund once received.", "retrieved_context": ["ctx a", "ctx b"], "thumbs": "up"},
    {"id": "R2", "brand": "novastyle", "question": "What's your return window?",
     "answer": "Sixty days from purchase.", "retrieved_context": ["ctx a"], "thumbs": "down"},
    {"id": "R3", "brand": "novahome", "question": "thanks",
     "answer": "You're welcome!", "retrieved_context": [], "thumbs": "up"},              # no context -> drop
    {"id": "R4", "brand": "novatech", "question": "Do you deliver to Spain on weekends?",
     "answer": "Yes.", "retrieved_context": ["ctx c"], "thumbs": "up"},                   # thumbs-up + short -> drop
    {"id": "R5", "brand": "novastyle", "question": "What's your return window?",
     "answer": "Thirty days if unused and in original packaging.", "retrieved_context": ["ctx a"], "thumbs": "up"},  # dup of R2 -> drop
    {"id": "R6", "brand": "novahome", "question": "Can I change the delivery address after dispatch?",
     "answer": "", "retrieved_context": ["ctx d"], "thumbs": None},                        # empty answer -> drop
    {"id": "R7", "brand": "novatech", "question": "Is WELCOME10 still valid for a first order?",
     "answer": "Yes, 10% off a first order over EUR 30, one code per order.", "retrieved_context": ["ctx e"], "thumbs": "up"},
]


class TestIsAnswerable:
    def test_needs_context_and_a_real_question(self):
        assert is_answerable(ROWS[0]) is True
        assert is_answerable(ROWS[2]) is False   # no context
        assert is_answerable({"question": "hi", "retrieved_context": ["x"]}) is False  # 1-word question


class TestExamplesFromLogs:
    def test_filters_and_dedupes(self):
        examples = examples_from_logs(ROWS)
        ids = [e.id for e in examples]
        assert ids == ["R1", "R2", "R7"]

    def test_maps_fields(self):
        examples = {e.id: e for e in examples_from_logs(ROWS)}
        r1 = examples["R1"]
        assert isinstance(r1, EvalExample)
        assert r1.question.startswith("How long")
        assert r1.context == ["ctx a", "ctx b"]
        assert r1.metadata == {"brand": "novatech", "thumbs": "up"}

    def test_attaches_reference_answer_from_gold(self):
        gold = {"What's your return window?": "30 days, unused, original packaging."}
        examples = {e.id: e for e in examples_from_logs(ROWS, gold=gold)}
        assert examples["R2"].reference_answer == "30 days, unused, original packaging."
        assert examples["R1"].reference_answer is None


class TestRealLogsFile:
    def test_prod_logs_produce_a_usable_dataset(self):
        examples = examples_from_logs(load_logs())
        assert len(examples) == 13
        ids = {e.id for e in examples}
        assert "LOG-008" not in ids and "LOG-014" not in ids   # no context
        assert "LOG-015" not in ids                             # duplicate question of LOG-002
        assert all(e.context for e in examples)
