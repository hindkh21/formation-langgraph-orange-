"""The second defense-in-depth layer: even if a malicious request slipped
past the guardrail (or the guardrail's patterns simply don't cover it),
model-generated code never runs on the host. It runs inside a throwaway
Docker container, built from `../../Dockerfile.sandbox` (build it once -
see brief.ipynb, section 4), with no network, a read-only root filesystem,
and hard resource limits.

Re-verify these flags empirically before trusting them (see
`tests/test_sandbox.py`) - "I added --network none" is not the same claim
as "I confirmed urllib can't reach the internet from inside this
container." This module's TODO was built by doing exactly that.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from langchain_core.tools import tool

from .datasets import resolve_dataset_path

SANDBOX_IMAGE = "novagroup-sandbox:latest"
TIMEOUT_SECONDS = 15


def _run_in_container(script_path: Path, dataset_path: Path) -> subprocess.CompletedProcess:
    """Build and run the `docker run` command with full isolation flags."""
    container_name = f"novasandbox-{uuid.uuid4().hex[:12]}"

    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        # --- Isolation flags ---
        "--network", "none",                     # no network access at all
        "--memory", "256m",                      # RAM ceiling
        "--memory-swap", "256m",                 # = memory: swap can't raise the ceiling
        "--cpus", "0.5",                         # half a CPU core max
        "--pids-limit", "64",                    # caps fork bombs
        "--cap-drop", "ALL",                     # drop all Linux capabilities
        "--security-opt", "no-new-privileges",   # no privilege escalation (setuid, sudo...)
        "--read-only",                           # root filesystem is read-only...
        "--tmpfs", "/tmp:rw,size=64m",           # ...except a small scratch /tmp in RAM
        "--user", "1000:1000",                   # non-root `sandboxuser` from Dockerfile.sandbox
        # --- Mounts: only the script and ONE allow-listed dataset, both read-only ---
        "-v",
        f"{script_path}:/code/script.py:ro",
        "-v",
        f"{dataset_path}:/data/input.csv:ro",
        SANDBOX_IMAGE,
        "python",
        "/code/script.py",
    ]

    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        # The `docker run` CLI process was killed by the timeout above, but
        # that does NOT stop the container itself - it would otherwise keep
        # running orphaned. Clean it up explicitly.
        subprocess.run(["docker", "kill", container_name], capture_output=True)
        raise


@tool
def run_python_analysis(code: str, dataset_name: str) -> str:
    """Run pandas analysis code against an allowed company dataset, inside
    an isolated sandbox.

    Args:
        code: Python source. Load the data with
            `pd.read_csv("/data/input.csv")` and `print()` whatever you
            want returned - nothing else is captured.
        dataset_name: One of the names returned by the `list_datasets` MCP
            tool (e.g. "sales_novatech").
    """
    dataset_path = resolve_dataset_path(dataset_name)  # same allow-list as the MCP server

    work_dir = Path(tempfile.mkdtemp(prefix="novasandbox-"))
    try:
        script_path = work_dir / "script.py"
        script_path.write_text(code)

        try:
            result = _run_in_container(script_path, dataset_path)
        except subprocess.TimeoutExpired:
            return f"Execution timed out after {TIMEOUT_SECONDS}s and was terminated."

        if result.returncode != 0:
            return f"Execution failed (exit {result.returncode}):\n{result.stderr[-2000:]}"
        return result.stdout[-4000:] or "(no output - did your code print() its result?)"
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)