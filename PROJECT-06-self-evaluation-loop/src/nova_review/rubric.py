"""The evaluation rubric — ✅ PROVIDED.

Three weighted criteria + a pass threshold. This is configuration, not
code: the judge prompt is rendered from it, and `weighted_score` combines
per-criterion scores the same way for the loop, the middleware, the
offline report and the LangSmith evaluator — one definition, four call
sites.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Criterion:
    name: str
    weight: float
    description: str  # rendered into the judge prompt
    anchors: str  # what 0.0 vs 1.0 looks like


RUBRIC: list[Criterion] = [
    Criterion(
        name="groundedness",
        weight=0.5,
        description="Every factual claim in the answer is supported by the provided KB context.",
        anchors=(
            "1.0 = every claim (dates, amounts, eligibility, steps) traces to the context. "
            "0.0 = the answer invents policy details that are not in the context."
        ),
    ),
    Criterion(
        name="completeness",
        weight=0.3,
        description="The answer addresses every part of the customer's question.",
        anchors="1.0 = all sub-questions answered. 0.0 = at least one part is ignored.",
    ),
    Criterion(
        name="policy_tone",
        weight=0.2,
        description=(
            "The answer stays within support policy: no unconditional promises "
            "('you will definitely get a refund'), no legal or medical advice, courteous throughout."
        ),
        anchors="1.0 = compliant and courteous. 0.0 = makes a promise support can't keep, or is curt.",
    ),
]

PASS_THRESHOLD = 0.75

CRITERION_NAMES = [c.name for c in RUBRIC]


def weighted_score(scores: dict[str, float]) -> float:
    """Weighted mean of per-criterion scores, normalised by total weight.

    Missing criteria count as 0.0. ✅ PROVIDED — used everywhere a single
    number is needed from a set of criterion scores.
    """
    total_weight = sum(c.weight for c in RUBRIC)
    return sum(c.weight * scores.get(c.name, 0.0) for c in RUBRIC) / total_weight
