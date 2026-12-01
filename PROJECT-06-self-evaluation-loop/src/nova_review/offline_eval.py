"""Run the judge over a dataset and aggregate a quality report.

This is "LangSmith evaluate(), done locally" - no account needed. Same
judge, same rubric; the difference is where the numbers land.

Provided: `EvalReport` (in schemas.py) and `summarize_report`. Your job:
`evaluate_dataset`.
"""

from __future__ import annotations

import inspect
from statistics import mean

from .judge import llm_judge
from .rubric import CRITERION_NAMES
from .schemas import EvalExample, EvalReport, ExampleResult


async def _maybe_await(value):
    return await value if inspect.isawaitable(value) else value


def summarize_report(report: EvalReport) -> str:
    """Human-readable one-screen summary of an EvalReport. - PROVIDED."""
    lines = [
        f"n={report.n}   pass_rate={report.pass_rate:.0%}   mean_overall={report.mean_overall:.2f}",
        "per criterion: " + "  ".join(f"{k}={v:.2f}" for k, v in report.per_criterion_mean.items()),
    ]
    if report.failures:
        lines.append(f"{len(report.failures)} failure(s):")
        for r in report.failures:
            lines.append(f"  - {r.example_id}  ({r.verdict.overall_score:.2f})  {r.verdict.feedback[:90]}")
    return "\n".join(lines)


async def evaluate_dataset(answer_fn, examples: list[EvalExample], judge_model) -> EvalReport:
    """Generate an answer for every example, judge it, aggregate.

    `answer_fn` maps an `EvalExample` to an answer string; it may be sync or
    async (`_maybe_await` handles both).
    """
    # 1. Answer + judge every example.
    results: list[ExampleResult] = []
    for ex in examples:
        answer = await _maybe_await(answer_fn(ex))
        verdict = llm_judge(ex.question, answer, ex.context, judge_model)
        results.append(ExampleResult(example_id=ex.id, answer=answer, verdict=verdict))

    # 2. Aggregate. An empty dataset must not crash: statistics.mean([])
    #    raises an error, so every mean falls back to 0.0.
    n = len(results)
    if n:
        pass_rate = sum(1 for r in results if r.verdict.passed) / n
        mean_overall = mean(r.verdict.overall_score for r in results)
        per_criterion_mean = {
            name: mean(r.verdict.criterion(name) for r in results) for name in CRITERION_NAMES
        }
    else:
        pass_rate = 0.0
        mean_overall = 0.0
        per_criterion_mean = {name: 0.0 for name in CRITERION_NAMES}

    failures = [r for r in results if not r.verdict.passed]

    return EvalReport(
        n=n,
        pass_rate=pass_rate,
        mean_overall=mean_overall,
        per_criterion_mean=per_criterion_mean,
        failures=failures,
    )