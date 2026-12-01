"""Assembles the NovaGroup Data Desk agent from all three defense layers.

`build_agent` is async because fetching tools from an MCP server is async
(`await client.get_tools()`) - see main.py for how it's invoked.
"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from .guardrail import GuardrailMiddleware
from .sandbox import run_python_analysis

CHAT_MODEL = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"

# `src/`, i.e. the parent of the nova_data_desk package - NOT the package
# directory itself. The MCP server is launched with `-m` from this directory.
SRC_DIR = Path(__file__).resolve().parent.parent

SYSTEM_PROMPT = (
    "You are the NovaGroup Data Desk assistant. You help business analysts "
    "explore company CSV datasets using Python/pandas.\n\n"
    "Workflow: call list_datasets to see what's available, call "
    "read_dataset first if you need to see the data's shape/columns before "
    "writing code, then call run_python_analysis with dataset_name set to "
    "one of the allowed names and code that reads "
    "pd.read_csv('/data/input.csv') and print()s the result.\n\n"
    "You can only ever access datasets by name, through these tools - "
    "there is no other way to reach company data, and you should never "
    "claim otherwise."
)


def _stringify_mcp_result(result) -> str:
    """MCP tool results come back from langchain_mcp_adapters as a list of
    content blocks (`[{"type": "text", "text": "...", "id": "..."}, ...]`),
    not a plain string. Some providers' APIs reject that "id" field when the
    block list is serialized as tool-message content - a known upstream
    issue (langchain-ai/langchain#34669), not something wrong in your code.
    Coerce to a plain string before it ever reaches the model.

    Provided - this is a workaround for an ecosystem rough edge, not part
    of the security lesson. Used by `_wrap_mcp_tool` below.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "\n".join(
            block.get("text", "") for block in result if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(result)


def _wrap_mcp_tool(mcp_tool: BaseTool) -> BaseTool:
    """Wrap one MCP-provided tool so its output is always a plain string.
    Provided - apply this to every tool from `client.get_tools()` before
    handing them to `create_agent`."""

    async def _coroutine(**kwargs):
        return _stringify_mcp_result(await mcp_tool.ainvoke(kwargs))

    return StructuredTool.from_function(
        coroutine=_coroutine,
        name=mcp_tool.name,
        description=mcp_tool.description,
        args_schema=mcp_tool.args_schema,
    )


async def build_agent():
    """Build the NovaGroup Data Desk agent: MCP data tools + sandboxed code
    execution, behind the input guardrail."""
    # 1. MCP client: launches mcp_server.py as a subprocess, speaking over
    #    stdin/stdout.
    #    - sys.executable: the SAME Python as this process (the gen_ai venv),
    #      so the server has the same installed packages. A bare "python"
    #      could resolve to another interpreter.
    #    - "-m nova_data_desk.mcp_server" + cwd=src/: runs the file as part
    #      of its package, so its relative import `from .datasets import ...`
    #      works.
    client = MultiServerMCPClient(
        {
            "nova_data_desk": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "nova_data_desk.mcp_server"],
                "cwd": str(SRC_DIR),
            }
        }
    )

    # 2. Fetch the MCP tools (async) and coerce their output to plain strings.
    mcp_tools = [_wrap_mcp_tool(t) for t in await client.get_tools()]

    # 3. MCP data tools + the sandboxed code-execution tool.
    tools = [*mcp_tools, run_python_analysis]

    # 4. Assemble, with the guardrail screening every request first.
    return create_agent(
        model=CHAT_MODEL,
        tools=tools,
        middleware=[GuardrailMiddleware()],
        system_prompt=SYSTEM_PROMPT,
    )