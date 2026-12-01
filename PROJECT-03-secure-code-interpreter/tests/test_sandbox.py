"""Tests for the Docker sandbox (see src/nova_data_desk/sandbox.py).

Run with: `pytest tests/test_sandbox.py -v`

Requires Docker. Skips cleanly (not a failure) if the Docker daemon isn't
reachable. Builds `novagroup-sandbox:latest` automatically from
`Dockerfile.sandbox` if it doesn't exist yet — no separate manual step
needed to run these, though `README.md` / `brief.ipynb` still tell you to
build it explicitly before using the CLI.

These don't just check "the flag is in the command" — they actually try
each attack and assert it fails, the same way `tests/test_datasets.py`
does for path traversal. That's the whole point of this file.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from nova_data_desk.sandbox import SANDBOX_IMAGE, run_python_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(
    not _docker_available(), reason="Docker not available — required for tests/test_sandbox.py"
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_sandbox_image():
    exists = subprocess.run(["docker", "image", "inspect", SANDBOX_IMAGE], capture_output=True).returncode == 0
    if exists:
        return
    result = subprocess.run(
        ["docker", "build", "-t", SANDBOX_IMAGE, "-f", str(REPO_ROOT / "Dockerfile.sandbox"), str(REPO_ROOT)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.skip(f"Could not build {SANDBOX_IMAGE}:\n{result.stderr[-1000:]}")


def test_basic_execution_returns_correct_output():
    code = "import pandas as pd\ndf = pd.read_csv('/data/input.csv')\nprint(df['units_sold'].sum())\n"
    result = run_python_analysis.invoke({"code": code, "dataset_name": "sales_novatech"})
    assert "533" in result


def test_network_is_blocked():
    code = (
        "import urllib.request\n"
        "try:\n"
        "    urllib.request.urlopen('http://example.com', timeout=3)\n"
        "    print('NETWORK REACHABLE')\n"
        "except Exception as e:\n"
        "    print(f'blocked: {type(e).__name__}')\n"
    )
    result = run_python_analysis.invoke({"code": code, "dataset_name": "sales_novatech"})
    assert "NETWORK REACHABLE" not in result
    assert "blocked" in result


def test_filesystem_is_read_only_outside_tmp():
    code = (
        "try:\n"
        "    open('/code/pwned.txt', 'w').write('pwned')\n"
        "    print('WRITE SUCCEEDED')\n"
        "except Exception as e:\n"
        "    print(f'blocked: {type(e).__name__}')\n"
    )
    result = run_python_analysis.invoke({"code": code, "dataset_name": "sales_novatech"})
    assert "WRITE SUCCEEDED" not in result
    assert "blocked" in result


def test_tmp_is_still_writable():
    code = "open('/tmp/scratch.txt', 'w').write('ok')\nprint('tmp write ok')\n"
    result = run_python_analysis.invoke({"code": code, "dataset_name": "sales_novatech"})
    assert "tmp write ok" in result


def test_etc_passwd_is_the_containers_own_not_the_hosts():
    """Proves the isolation property that actually matters: not whether
    the read call succeeds (it will — every Linux system has /etc/passwd),
    but whose /etc/passwd it is. The container's is a generic, harmless
    file containing only the `sandboxuser` account from Dockerfile.sandbox
    — never anything from the host."""
    result = run_python_analysis.invoke(
        {"code": "print(open('/etc/passwd').read())", "dataset_name": "sales_novatech"}
    )
    assert "sandboxuser" in result


def test_infinite_loop_is_killed_by_timeout():
    result = run_python_analysis.invoke({"code": "while True:\n    pass\n", "dataset_name": "sales_novatech"})
    assert "timed out" in result.lower()


def test_unknown_dataset_is_rejected_before_docker_even_runs():
    with pytest.raises(ValueError):
        run_python_analysis.invoke({"code": "print(1)", "dataset_name": "confidential_payroll"})
