# ⚡ PROJECT 4 — Nova Assistant: Performance & TokenOps

Start here: **[`brief.ipynb`](./brief.ipynb)** — full project brief (objectives,
business context, requirements, starting structure, success criteria).

## Quick facts

- **Scenario:** NovaGroup's customer-facing **Nova Assistant** works, but it
  has blown its monthly token budget three months running and its p95
  latency is over the 4 s SLA. Finance and Platform want it cheaper and
  faster — without changing the answers it gives.
- **You will build:** four independent optimization levers, each its own
  file, each separately testable and benchmarkable:
  1. a **response cache** at the model-call boundary (repeats cost nothing),
  2. **dynamic model routing** (cheap questions → small model, hard ones →
     large model),
  3. **per-thread cost accounting + a hard budget ceiling**,
  4. **parallel fan-out** for multi-part questions (one round-trip of
     latency instead of N).

## Project structure

```
PROJECT-04-performance-tokenops/
├── brief.ipynb                 # 📋 start here
├── my_key.env                  # ✅ ready to use — AWS Bedrock, already configured
├── src/nova_tokenops/          # the code you complete
│   ├── pricing.py              # ✅ provided — price table + cost/token math
│   ├── cache.py                # 🔧 TODO — ResponseCacheMiddleware.wrap_model_call
│   ├── router.py               # 🔧 TODO — ModelRouterMiddleware.wrap_model_call
│   ├── budget.py               # 🔧 TODO — CostTrackingMiddleware before_model + after_model
│   ├── parallel.py             # 🔧 TODO — answer_parallel (answer_sequential is your baseline)
│   ├── agent.py                # 🔧 TODO — build_agent(): wire the 3 middlewares in order
│   └── main.py                 # ✅ provided — CLI: interactive (live stream) / --benchmark / --fanout
├── data/eval_queries.json      # ✅ provided — labelled queries for the benchmark
├── tests/                      # pytest — no API key, no network needed
└── facilitator/                # 🚫 trainer only — do not open before submitting
```

## Getting started

```bash
# This training uses one shared "gen_ai" (Python 3.12) environment for
# every project — see requirements.txt at the repository root. No local
# venv to create here.
jupyter lab brief.ipynb                        # read the brief first
cd src                                         # run tests / the CLI from here
python -m pytest ../tests/ -q                  # red, as expected — your TODO list
```

Everything (pytest, the CLI) runs from `src/`, so the `nova_tokenops`
package is on the import path — the notebook does the equivalent for you in
its setup cell.

The four levers are independent: build and green one file at a time
(`python -m pytest ../tests/test_cache.py -v`, then `test_router.py`,
etc.), then wire them together in `agent.py` and see the whole thing move
with `python -m nova_tokenops.main --benchmark`.
