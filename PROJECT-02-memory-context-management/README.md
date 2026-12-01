# 🧠 PROJECT 2 — NovaWealth Advisor: Memory & Context Management

Start here: **[`brief.ipynb`](./brief.ipynb)** — full project brief (objectives,
business context, requirements, starting structure, success criteria).

## Quick facts

- **Scenario:** NovaWealth (NovaGroup's fintech arm) runs a virtual wealth
  advisor that forgets a client's risk profile the moment a session ends,
  and stuffs every tool + the full chat history into every prompt —
  expensive, and it degrades on long conversations.
- **You will build:** a Postgres-backed advisor with real long-term memory
  (survives disconnects), automatic context compression that preserves the
  facts that matter, and dynamic tool/prompt injection so the model only
  ever sees what's relevant to the current conversation step.

## Project structure

```
PROJECT-02-memory-context-management/
├── brief.ipynb               # 📋 start here
├── docker-compose.yml         # local Postgres for the checkpointer + store
├── my_key.env                  # ✅ ready to use — AWS Bedrock + DATABASE_URL, already configured
├── src/novawealth_advisor/    # the code you complete
│   ├── db.py                  # TODO: get_store (get_checkpointer is your reference)
│   ├── skills.py               # TODO: register market_update + portfolio_review skills
│   ├── tools.py                 # TODO: 3 tools (market snapshot, portfolio, tax)
│   ├── middleware.py            # TODO: DynamicSkillMiddleware + ContextCompressionMiddleware
│   ├── agent.py                  # TODO: wire it all together
│   ├── state.py                  # provided — custom AgentState fields
│   └── main.py                    # provided — CLI, incl. the reconnect demo
├── data/                       # provided mock fixtures
├── tests/                      # pytest — run test_skills.py/test_middleware.py
│                                # early (no infra needed), test_persistence.py once
│                                # `docker compose up -d db` is running
└── facilitator/                # (trainer only — do not open before submitting)
```

## Getting started

```bash
# This training uses one shared "gen_ai" (Python 3.12) environment for
# every project — see requirements.txt at the repository root. No local
# venv to create here.
docker compose up -d db                # start Postgres
jupyter lab brief.ipynb               # read the brief first
cd src                                # run tests / the CLI from here
python -m pytest ../tests/test_skills.py ../tests/test_middleware.py -v   # no infra needed
```
