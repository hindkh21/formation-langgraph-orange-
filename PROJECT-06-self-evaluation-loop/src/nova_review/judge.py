"""The LLM-as-a-judge.

`llm_judge` scores an answer against `rubric.RUBRIC` using the model's
**structured output**, then applies the rubric weights + threshold to
decide pass/fail. The model scores criteria; your code decides the verdict.

Provided for you: the prompt builder and the failure summariser. Your job
is to wire the structured-output call and assemble the `JudgeVerdict`.
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .rubric import PASS_THRESHOLD, RUBRIC, weighted_score
from .schemas import CriterionScore, JudgeVerdict, RawJudgeScores

JUDGE_SYSTEM = (
    "You are a strict QA reviewer for NovaGroup customer-support answers. "
    "You score a drafted answer against a fixed rubric. Be harsh about "
    "unsupported claims: if a policy detail (a date, an amount, an "
    "eligibility rule) is not in the provided context, that is not "
    "grounded, no matter how plausible it sounds. Score each criterion "
    "from 0.0 to 1.0 and give a one-sentence reason."
)


def build_judge_prompt(question: str, answer: str, context: list[str]) -> list[BaseMessage]:
    """Render the rubric + the item under review into a chat prompt. ✅ PROVIDED."""
    criteria_block = "\n".join(
        f"- {c.name} (weight {c.weight}): {c.description}\n    {c.anchors}" for c in RUBRIC
    )
    context_block = "\n".join(f"[{i + 1}] {snippet}" for i, snippet in enumerate(context)) or "(no context retrieved)"
    user = (
        f"RUBRIC\n{criteria_block}\n\n"
        f"CUSTOMER QUESTION\n{question}\n\n"
        f"KB CONTEXT (the only facts the answer may rely on)\n{context_block}\n\n"
        f"DRAFT ANSWER TO REVIEW\n{answer}\n\n"
        f"Return one score per rubric criterion, using the exact criterion names above."
    )
    return [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=user)]


def summarize_failures(scores: list[CriterionScore], threshold: float = 0.7) -> str:
    """One actionable paragraph naming the criteria that scored below
    `threshold` and why. ✅ PROVIDED — use this for `JudgeVerdict.feedback`."""
    weak = [s for s in scores if s.score < threshold]
    if not weak:
        return "No blocking issues; the answer meets the rubric."
    return "Fix these before sending: " + " ".join(f"[{s.name}] {s.reason}" for s in weak)


def llm_judge(question: str, answer: str, context: list[str], model) -> JudgeVerdict:
        # 1. Build the prompt: rubric + question + KB context + draft answer.
    prompt = build_judge_prompt(question, answer, context)

    # 2. Structured output: the model MUST return one score per criterion.
    raw = model.with_structured_output(RawJudgeScores).invoke(prompt)

    # 3-4. Our code (not the model) applies the rubric weights.
    by_name = {s.name: s.score for s in raw.scores}
    overall = weighted_score(by_name)

    # 5. Our code (not the model) decides pass/fail against the threshold.
    passed = overall >= PASS_THRESHOLD

    # 6. Actionable feedback: the criteria that scored too low, and why.
    feedback = summarize_failures(raw.scores)

    # 7. Assemble the verdict.
    return JudgeVerdict(
        criteria=raw.scores,
        overall_score=overall,
        passed=passed,
        feedback=feedback,
    )