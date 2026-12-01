"""Lever 4/4 — answer multi-part questions with concurrent sub-calls.

A prompt like *"What's our return policy, how long does delivery take, and
do you ship to Canada?"* is really three independent questions. Answered
one clause at a time that's three sequential round-trips of latency.
Answered concurrently it's one round-trip of latency (the calls overlap),
for the same token spend.

``answer_sequential`` is the baseline you're beating. ``answer_parallel``
is the TODO. Both must return the *same* answers in the *same* order — the
only thing that changes is wall-clock time.

This one is a plain async helper, not middleware: it's a distinct code
path the ``--benchmark`` CLI calls directly, so it can be built and timed
in isolation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

# Split on question marks, semicolons, commas, newlines, and the
# connectors "and" / "also". Crude on purpose — a real splitter would be
# its own project.
_SPLIT = re.compile(r"\s*(?:[?;,\n]|\band\b|\balso\b)\s*", re.IGNORECASE)


@dataclass
class FanOutResult:
    """One answer per sub-question, plus a single merged reply."""

    sub_questions: list[str]
    answers: list[str]
    merged: str


def split_question(text: str) -> list[str]:
    """Break a compound request into independent sub-questions. ✅ PROVIDED.

    Keeps only fragments of two or more words, so stray punctuation doesn't
    produce empty "questions".
    """
    parts = [fragment.strip(" ?.\t") for fragment in _SPLIT.split(text)]
    return [part for part in parts if len(part.split()) >= 2]


def merge_answers(question: str, sub_questions: list[str], answers: list[str]) -> str:
    """Stitch the sub-answers back into one reply. ✅ PROVIDED."""
    lines = [f"Q: {question}", ""]
    for sub, answer in zip(sub_questions, answers):
        lines.append(f"- {sub}? {answer}")
    return "\n".join(lines)


def _content(message: object) -> str:
    text = getattr(message, "content", message)
    return text if isinstance(text, str) else str(text)


async def answer_sequential(question: str, model: BaseChatModel) -> FanOutResult:
    """Baseline: answer each sub-question one after another. ✅ PROVIDED.

    This is the thing ``answer_parallel`` has to beat on latency while
    returning identical content.
    """
    subs = split_question(question) or [question]
    answers: list[str] = []
    for sub in subs:
        response = await model.ainvoke([HumanMessage(content=sub)])
        answers.append(_content(response))
    return FanOutResult(sub_questions=subs, answers=answers, merged=merge_answers(question, subs, answers))


async def answer_parallel(
    question: str,
    model: BaseChatModel,
    *,
    max_concurrency: int = 5,
) -> FanOutResult:
    """Answer every sub-question concurrently, then merge.

    # TODO:
    # 1. subs = split_question(question) or [question]
    # 2. Fire all sub-questions at the model at once. Simplest:
    #        responses = await model.abatch(
    #            [[HumanMessage(content=sub)] for sub in subs],
    #            config={"max_concurrency": max_concurrency},
    #        )
    #    (asyncio.gather over model.ainvoke also works — but keep a
    #     concurrency cap so a 40-part question doesn't open 40 sockets.)
    # 3. answers = [_content(r) for r in responses]   # same order as subs
    # 4. return FanOutResult(sub_questions=subs, answers=answers,
    #                        merged=merge_answers(question, subs, answers))
    """
        # 1. Split the compound request into independent sub-questions.
    subs = split_question(question) or [question]

    # 2. Send them all at once, with a cap on simultaneous calls.
    #    abatch returns the responses in the SAME order as the inputs.
    responses = await model.abatch(
        [[HumanMessage(content=sub)] for sub in subs],
        config={"max_concurrency": max_concurrency},
    )

    # 3. Extract the text of each answer, in the same order as subs.
    answers = [_content(r) for r in responses]

    # 4. Same structure as answer_sequential: only the wall-clock time changes.
    return FanOutResult(
        sub_questions=subs,
        answers=answers,
        merged=merge_answers(question, subs, answers),
    )
