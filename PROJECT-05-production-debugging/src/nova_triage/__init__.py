"""NovaGroup support-triage — the system you're on call for.

This package is a **deliberately broken** async multi-agent system (see
../brief.ipynb). A supervisor routes each customer message to one of three
specialist nodes:

- `router.py`  — the supervisor: classify intent, pick a specialist.
- `agents.py`  — the `billing`, `tech` and `orders` specialist nodes.
- `tools.py`   — the tools the specialists call (`lookup_order`,
                 `run_diagnostic`, ...).
- `graph.py`   — wires it all into one async `StateGraph`.
- `config.py`  — builds the per-run tracing config (run name, tags,
                 metadata) sent to LangSmith.
- `tracing.py` — a local trace collector, so you can debug without a
                 LangSmith account. Provided, working — read it first.

Five production incidents are recorded in `data/incidents.json`. Incident 1
has already been diagnosed and fixed (see `POSTMORTEM.md` for how). The
other four are yours. **Debug from the traces, not from `print`.**
"""

__all__ = ["state", "tracing", "config", "router", "agents", "tools", "graph", "paths"]
