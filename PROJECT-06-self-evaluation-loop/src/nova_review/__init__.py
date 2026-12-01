"""Nova Answers — a self-correcting, self-evaluating support-answer desk.

This package is the starting skeleton for PROJECT 6 (see ../brief.ipynb).
You build one feedback loop, three ways it plugs in, and the machinery to
measure it:

- `judge.py`        — the LLM-as-a-judge: score an answer against a rubric.
- `loop.py`         — the loop as an explicit graph: generate -> evaluate
                      -> {accept | revise}, bounded.
- `middleware.py`   — the same loop as a `create_agent` middleware
                      (`after_model` + `jump_to: "model"`).
- `dataset.py`      — turn raw production logs into an eval dataset.
- `offline_eval.py` — run the judge over the dataset, aggregate a report.
- `langsmith_eval.py` — push the dataset to LangSmith and run
                        `evaluate()` with a judge evaluator.

Provided and working: `schemas.py`, `rubric.py`, `kb.py`, the `generate` /
`evaluate` nodes, the graph wiring, the CLI, and the dataset/report
printers.
"""

__all__ = [
    "schemas",
    "rubric",
    "kb",
    "paths",
    "judge",
    "loop",
    "middleware",
    "dataset",
    "offline_eval",
    "langsmith_eval",
]
