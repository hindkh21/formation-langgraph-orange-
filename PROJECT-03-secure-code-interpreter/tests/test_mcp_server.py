"""Tests for the MCP server (see src/nova_data_desk/mcp_server.py).

Run with: `pytest tests/test_mcp_server.py -v`

No LLM, no API key needed — this talks to the real MCP server (spawned as
a stdio subprocess, exactly like the agent will) using the SAME
`MultiServerMCPClient` the agent uses, so it exercises the real
integration path, not a mock of it. It only depends on `datasets.py`
being implemented (`mcp_server.py` itself is provided).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from langchain_mcp_adapters.client import MultiServerMCPClient

# Import location under test — PYTHONPATH decides whether this is the
# trainee skeleton (src/) or facilitator/solution/. Whichever it is,
# nova_data_desk's parent directory is the right `cwd` for `-m
# nova_data_desk.mcp_server` (it uses a relative import internally).
import nova_data_desk

SRC_DIR = Path(nova_data_desk.__file__).resolve().parent.parent


def _text(result) -> str:
    """MCP tool results come back as a list of content blocks
    (`[{"type": "text", "text": "...", "id": "..."}, ...]`), not a plain
    string — confirmed by actually calling it, not assumed. Join the text
    blocks so tests can make ordinary string assertions."""
    if isinstance(result, str):
        return result
    return "\n".join(block["text"] for block in result if block.get("type") == "text")


async def _get_tools() -> dict:
    client = MultiServerMCPClient(
        {
            "company_data": {
                "transport": "stdio",
                # sys.executable, not the bare string "python" — must be
                # the SAME interpreter running pytest, or the subprocess
                # won't have the `mcp` package (or nova_data_desk) available.
                "command": sys.executable,
                "args": ["-m", "nova_data_desk.mcp_server"],
                "cwd": str(SRC_DIR),
            }
        }
    )
    tools = await client.get_tools()
    return {t.name: t for t in tools}


@pytest.mark.asyncio
async def test_list_datasets_returns_allowed_names():
    tools = await _get_tools()
    result = _text(await tools["list_datasets"].ainvoke({}))
    assert "sales_novatech" in result
    assert "inventory_novahome" in result


@pytest.mark.asyncio
async def test_read_dataset_returns_csv_content():
    tools = await _get_tools()
    result = _text(await tools["read_dataset"].ainvoke({"name": "sales_novatech"}))
    assert "order_id" in result  # CSV header
    assert "NT-1001" in result


@pytest.mark.asyncio
async def test_read_dataset_rejects_unknown_name():
    tools = await _get_tools()
    result = _text(await tools["read_dataset"].ainvoke({"name": "does_not_exist"}))
    assert "error" in result.lower()


@pytest.mark.asyncio
async def test_untrusted_file_is_not_servable_by_any_name():
    """The core security property of this layer: no matter what name is
    tried, the decoy confidential file must never come back."""
    tools = await _get_tools()
    for name in ["confidential_payroll", "../untrusted/confidential_payroll", "/etc/passwd"]:
        result = _text(await tools["read_dataset"].ainvoke({"name": name}))
        assert "DECOY" not in result
        assert "error" in result.lower()
