"""NovaGroup Data Desk — a secure, self-service data-analyst agent.

This package is the starting skeleton for PROJECT 3 (see ../brief.ipynb).
Three defense-in-depth layers, each addressing one finding from the
pre-launch security review (see brief.ipynb, Business Context):

1. `guardrail.py`   — screens incoming requests BEFORE they reach the graph.
2. `sandbox.py`      — runs model-generated code in an isolated, ephemeral,
                        network-disabled Docker container.
3. `mcp_server.py` /
   `datasets.py`      — exposes only an explicit allow-list of company
                        datasets, never the filesystem at large.

None of these three is a substitute for the other two — that's the point.
"""

__all__ = ["datasets", "guardrail", "sandbox", "mcp_server", "agent"]
