# 🔁 PROJECT 6 — The Self-Correcting Answer Desk

Start here: **[`brief.ipynb`](./brief.ipynb)** — full project brief (objectives,
business context, requirements, starting structure, success criteria).

## Quick facts

- **Scenario:** NovaGroup's **Nova Answers** drafts KB-grounded support
  replies. QA sampling finds ~1 in 4 drafts ships with an invented policy
  detail, an unanswered half of a question, or an off-policy promise.
- **You will build:** a complete feedback loop — `generate → evaluate
  (LLM-as-judge, against a rubric) → {accept | revise}`, bounded — plus
  everything needed to *measure* it:
  1. the **judge** (`judge.py`) — structured-output scoring vs. a weighted rubric,
  2. the loop as an **explicit graph** (`loop.py`),
  3. the same loop as a **`create_agent` middleware** (`middleware.py`),
  4. an **eval dataset built from production logs** (`dataset.py`),
  5. an **offline batch report** (`offline_eval.py`),
  6. the **LangSmith `evaluate()`** path (`langsmith_eval.py`).

## Project structure

```
PROJECT-06-self-evaluation-loop/
├── brief.ipynb                # 📋 start here
├── my_key.env                  # ✅ ready to use — AWS Bedrock, already configured (LangSmith optional, commented out)
├── src/nova_review/
│   ├── schemas.py / rubric.py / kb.py / paths.py   # ✅ provided
│   ├── judge.py               # 🔧 TODO — llm_judge()  (prompt builder + summariser provided)
│   ├── loop.py                # 🔧 TODO — revise_node + route_after_eval  (generate/evaluate/wiring provided)
│   ├── middleware.py          # 🔧 TODO — SelfCorrectionMiddleware.after_model
│   ├── dataset.py             # 🔧 TODO — examples_from_logs()  (loader + is_answerable provided)
│   ├── offline_eval.py        # 🔧 TODO — evaluate_dataset()  (report + printer provided)
│   ├── langsmith_eval.py      # 🔧 TODO — groundedness_evaluator()  (push/target/runner provided)
│   └── main.py                # ✅ provided — CLI
├── data/
│   ├── kb.json                # support knowledge base
│   ├── prod_logs.jsonl        # ~16 raw production runs
│   └── gold.jsonl             # a few reference answers (LangSmith path)
├── tests/                     # pytest — 6 files, offline (fake model + fake judge)
└── facilitator/               # 🚫 trainer only
```

## Getting started

```bash
# This training uses one shared "gen_ai" (Python 3.12) environment for
# every project — see requirements.txt at the repository root. No local
# venv to create here.
cd src                                         # run tests / the CLI from here
python -m pytest ../tests/ -q                  # red — your TODO list
python -m nova_review.main --build-dataset     # offline: see the eval dataset
python -m nova_review.main --ask "What's your return window and refund timing?"
```

Everything runs from `src/`, so `nova_review` is on the import path. The
pytest suite is fully offline (`tests/test_langsmith_eval.py` has one live
test that's *skipped* without `LANGSMITH_API_KEY`). Suggested build order:
**`judge.py` → `loop.py` → `middleware.py` → `dataset.py` →
`offline_eval.py` → `langsmith_eval.py`** (the later files call `llm_judge`).
