"""Typed data shapes — ✅ PROVIDED, no changes needed.

`RawJudgeScores` is what the judge *LLM* returns (structured output).
`JudgeVerdict` is what your `llm_judge` returns after applying the rubric
weights and threshold. Keep them separate: the model scores criteria, your
code decides pass/fail.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class CriterionScore(BaseModel):
    """One rubric criterion, scored 0.0–1.0 with a short rationale."""

    name: str = Field(description="rubric criterion name, e.g. 'groundedness'")
    score: float = Field(ge=0.0, le=1.0)
    reason: str = Field(description="one sentence: why this score")


class RawJudgeScores(BaseModel):
    """The judge LLM's structured output: one CriterionScore per rubric criterion."""

    scores: list[CriterionScore]


class JudgeVerdict(BaseModel):
    """The evaluated verdict your `llm_judge` returns."""

    criteria: list[CriterionScore]
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    feedback: str = Field(description="actionable notes the reviser can act on")

    def criterion(self, name: str) -> float:
        for c in self.criteria:
            if c.name == name:
                return c.score
        return 0.0


class EvalExample(BaseModel):
    """One row of an evaluation dataset."""

    id: str
    question: str
    context: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    metadata: dict = Field(default_factory=dict)


class ExampleResult(BaseModel):
    """The judged outcome for one EvalExample."""

    example_id: str
    answer: str
    verdict: JudgeVerdict


class EvalReport(BaseModel):
    """Aggregate quality report over a dataset."""

    n: int
    pass_rate: float
    mean_overall: float
    per_criterion_mean: dict[str, float]
    failures: list[ExampleResult] = Field(default_factory=list)
