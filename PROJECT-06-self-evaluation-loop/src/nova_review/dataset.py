"""Turn raw production logs into an evaluation dataset.

`prod_logs.jsonl` is a dump of real runs: `question`, `answer`,
`retrieved_context`, a thumbs signal, `brand`. Not all of it is worth
evaluating. Your job: filter it down and map what's left to `EvalExample`.

Provided: the loader and one filter (`is_answerable`).
"""

from __future__ import annotations

import json

from .paths import DATA_DIR
from .schemas import EvalExample


def load_logs(path=None) -> list[dict]:
    """Read `prod_logs.jsonl` (one JSON object per line). - PROVIDED."""
    path = path or (DATA_DIR / "prod_logs.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold(path=None) -> dict[str, str]:
    """Read `gold.jsonl` into a `{question: reference_answer}` map. - PROVIDED."""
    path = path or (DATA_DIR / "gold.jsonl")
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["question"]] = row["reference_answer"]
    return out


def is_answerable(row: dict) -> bool:
    """A row is worth grading only if there was context to ground against
    and the question is a real question. - PROVIDED."""
    return bool(row.get("retrieved_context")) and len(row.get("question", "").split()) >= 3


def examples_from_logs(rows: list[dict], gold: dict[str, str] | None = None) -> list[EvalExample]:
    """Filter `rows` and map the survivors to `EvalExample`.

    Keep a row only if it is answerable, has a non-empty answer, and is not
    a short (< 40 chars) answer the customer liked. De-duplicate by question
    (first occurrence wins).
    """
    gold = gold or {}
    seen_questions: set[str] = set()
    examples: list[EvalExample] = []

    for row in rows:
        # Filter 1: there must be context to ground against, and a real question.
        if not is_answerable(row):
            continue

        # Filter 2: there must be an answer to evaluate.
        answer = row.get("answer") or ""
        if not answer.strip():
            continue

        # Filter 3: a short answer the customer liked is trivially fine.
        # It tells the eval nothing, so skip it.
        if row.get("thumbs") == "up" and len(answer) < 40:
            continue

        # De-duplicate by question: keep the first occurrence only.
        question = row["question"]
        if question in seen_questions:
            continue
        seen_questions.add(question)

        # Map the survivor to the eval format.
        examples.append(
            EvalExample(
                id=row["id"],
                question=question,
                context=row["retrieved_context"],
                reference_answer=gold.get(question),
                metadata={"brand": row.get("brand"), "thumbs": row.get("thumbs")},
            )
        )

    return examples