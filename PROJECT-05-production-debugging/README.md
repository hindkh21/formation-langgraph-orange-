# 🔍 PROJECT 5 — The Agentic Escape Game: Debugging Production

Start here: **[`brief.ipynb`](./brief.ipynb)** — full project brief (objectives,
business context, the five incidents, starting structure, success criteria).

## Quick facts

- **Scenario:** NovaGroup's async support-triage system (a supervisor
  routing customers to `billing` / `tech` / `orders` specialist nodes)
  shipped Friday. Over the weekend CSAT cratered, the LLM bill spiked, and
  on-call got paged for latency. The author is on leave. You have the
  running code, LangSmith tracing already wired in, and **5 recorded
  production incidents**.
- **The rule:** diagnose each incident **from the traces**, not by
  scattering `print()`. Then fix the code and write the post-mortem.
- **You will fix:** a tracing config that makes 12k production runs
  impossible to tell apart, a tool error that's swallowed twice, a node
  that drops the customer's message before the model sees it, and a retry
  storm that hits the recursion limit. (Incident 1 — a misrouting bug —
  comes already fixed, as the worked example.)

## Suggested order

Work through the incidents **in numeric order** — the numbering *is* the
suggested order, easiest first:

1. **INC-01** (`router.py`) — ✅ already fixed, read it as the worked example.
2. **INC-02** (`config.py`) — pure function, no graph run needed. Warm-up.
3. **INC-03** (`tools.py` + `agents.py`) — the trace vs. the answer disagree.
4. **INC-04** (`agents.py`) — inspect one chat-model span's input.
5. **INC-05** (`agents.py`) — the retry-storm signature; the trickiest fix.

## Project structure

```
PROJECT-05-production-debugging/
├── brief.ipynb                # 📋 start here
├── POSTMORTEM.md              # ✍️ your deliverable — 1 row per incident (row 1 done for you)
├── my_key.env                  # ✅ ready to use — AWS Bedrock, already configured (LangSmith optional, commented out)
├── src/nova_triage/           # the broken system you debug + fix
│   ├── tracing.py             # ✅ SpanCollector + summarize_trace — your offline LangSmith. Read this first.
│   ├── router.py              # ✅ incident 1 fixed here (worked example)
│   ├── config.py              # 🐛 incident 2 lives in here
│   ├── tools.py               # 🐛 incident 3 (part 1) lives in here
│   ├── agents.py              # 🐛 incidents 3 (part 2), 4 & 5 live in here
│   ├── graph.py / state.py / paths.py / main.py   # ✅ provided
├── data/
│   ├── incidents.json         # the 5 incidents: query, brand, expected, symptom
│   └── orders.json            # mock order DB
├── tests/                     # pytest — one file per incident, all offline (fake model, no key)
└── facilitator/               # 🚫 trainer only — do not open before submitting
```

## Getting started

```bash
# This training uses one shared "gen_ai" (Python 3.12) environment for
# every project — see requirements.txt at the repository root. No local
# venv to create here.
cd src                                         # run tests / the CLI from here
python -m pytest ../tests/ -q                  # incident 1 green, incidents 2–5 red — your list
python -m nova_triage.main --incident 1        # replay one incident + print its trace
python -m nova_triage.main --all               # replay all five
```

Everything runs from `src/`, so the `nova_triage` package is on the import
path. The pytest suite runs entirely offline. From the CLI, incidents
1/2/3 also run offline; 4/5 involve a model call so need AWS Bedrock access.
Set `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` to also see every run in
https://smith.langchain.com.

Work one incident at a time: read its trace, find the bug, fix it, fill in
its `POSTMORTEM.md` row, get `python -m pytest ../tests/test_incident_N_*.py` green.
