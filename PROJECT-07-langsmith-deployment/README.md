# 🚢 PROJECT 7 — Nova Support, Now as a Service

Start here: **[`brief.ipynb`](./brief.ipynb)** — full project brief (objectives,
business context, requirements, starting structure, success criteria).

## Quick facts

- **Scenario:** NovaGroup's multi-brand support agent (PROJECT 1) only runs in a
  notebook. Web, mobile and CRM need it as an **HTTP service**: one deployment
  for three brands, conversations kept on the server, no silent brand fallback.
- **You will build:**
  1. the **graph factory** (`deploy_graph.py`) — the right brand's agent per run,
  2. the **packaging** (`langgraph.json` + the image's `requirements.txt`),
  3. the **SDK client** (`nova_client/client.py`, already provided) — one
     assistant per brand, stateless runs, threads, token streaming, server-side errors,
  4. the **post-deployment smoke test** (`nova_client/smoke.py`, already provided), run against
     `langgraph dev` and `langgraph up` — both free, with LangGraph Studio as the debugger.

## Project structure

```
PROJECT-07-langsmith-deployment/
├── brief.ipynb                # 📋 start here
├── src/                       # = the deployable app
│   ├── langgraph.json         # 🔧 TODO — graph id, env file, python_version
│   ├── requirements.txt       # 🔧 TODO — the Docker image's dependencies
│   ├── my_key.env             # ✅ AWS region (LANGSMITH_* needed for `langgraph up`)
│   ├── deploy_graph.py        # 🔧 TODO — resolve_brand_id() + make_graph()
│   ├── novagroup_support/     # ✅ PROJECT 1's agent — frozen
│   ├── data/                  # ✅ mock orders / customers
│   └── nova_client/
│       ├── client.py          # ✅ provided — 6 functions (ask() is the reference example)
│       ├── smoke.py           # ✅ provided — run_case()
│       └── main.py            # ✅ provided — CLI
├── tests/                     # pytest — offline fake SDK client + live tests (skipped without a server)
└── facilitator/               # 🚫 trainer only — not distributed
```

## Getting started

```bash
# This training uses one shared "gen_ai" (Python 3.12) environment for
# every project — see requirements.txt at the repository root. No local
# venv to create here (src/requirements.txt is for the Docker image).
cd src                                     # run everything from here
python -m pytest ../tests/ -q              # red — your TODO list (deploy_graph.py + langgraph.json + requirements.txt)
langgraph dev --allow-blocking             # other terminal, once deploy_graph + langgraph.json pass
python -m nova_client.smoke                # 4/4 to move on to `langgraph up --port 8124`
```

Suggested build order: **`deploy_graph.py` → `langgraph.json` +
`requirements.txt` → `langgraph dev` + Studio → `client.py` (already provided,
read it) → `smoke.py` (already provided) → `langgraph up`**.
