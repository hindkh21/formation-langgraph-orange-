"""The third defense-in-depth layer: a minimal MCP server that exposes
ONLY the explicit dataset allow-list from `datasets.py` — never the
filesystem at large. The agent can only ever ask for data by NAME, from a
fixed, known set; it never gets a real filesystem path.

Provided as your reference for what "controlled data exposure via MCP"
looks like end to end. It relies entirely on `datasets.resolve_dataset_path`
for its safety — once you've implemented that TODO, this file needs no
changes.

Run standalone to sanity-check it (`python -m nova_data_desk.mcp_server`
briefly starts it — Ctrl+C to stop; normally it's launched as a subprocess
by `MultiServerMCPClient`, see agent.py). Test it properly with
`tests/test_mcp_server.py`, which talks to it exactly the way the agent
will.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .datasets import ALLOWED_DATASETS, resolve_dataset_path

mcp = FastMCP("NovaGroupCompanyData")


@mcp.tool()
def list_datasets() -> list[str]:
    """List the company datasets available for analysis."""
    return list(ALLOWED_DATASETS)


@mcp.tool()
def read_dataset(name: str) -> str:
    """Read the full contents of an allowed company dataset, as CSV text.

    Args:
        name: A dataset name from `list_datasets` (e.g. "sales_novatech").
    """
    try:
        path = resolve_dataset_path(name)
    except ValueError as e:
        return f"Error: {e}"
    return path.read_text(encoding="utf-8")


if __name__ == "__main__":
    mcp.run()
