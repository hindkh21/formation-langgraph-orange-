"""Step 2 — packaging: `langgraph.json` + the deployment `requirements.txt`.

These files are only read by `langgraph dev` / `langgraph up`, so a mistake
in them is invisible in a notebook and only shows up when the server
starts (or, worse, at the first request). These tests catch it earlier.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

import deploy_graph

APP_DIR = Path(deploy_graph.__file__).resolve().parent  # where langgraph.json lives
LOCAL_MODULES = {"novagroup_support", "deploy_graph"}
# import name -> PyPI distribution name, for the imports that differ.
DIST_NAME = {"langchain_core": "langchain-core", "dotenv": "python-dotenv"}
# Needed at runtime but never imported by name in the graph's code.
RUNTIME_ONLY = {"langchain-aws", "boto3"}


@pytest.fixture(scope="module")
def config():
    path = APP_DIR / "langgraph.json"
    assert path.exists(), f"missing {path}"
    return json.loads(path.read_text())


def _pins(path: Path, strict: bool = True) -> dict[str, str]:
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.\-\[\]]+)\s*==\s*([^\s;]+)", line)
        if not match:
            assert not strict, f"unpinned or malformed requirement: {line!r} (use name==version)"
            continue
        name = re.sub(r"\[.*\]", "", match.group(1)).lower().replace("_", "-")
        pins[name] = match.group(2)
    return pins


def _third_party_imports() -> set[str]:
    files = [APP_DIR / "deploy_graph.py", *(APP_DIR / "novagroup_support").glob("*.py")]
    names = set()
    for f in files:
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    names -= set(sys.stdlib_module_names) | LOCAL_MODULES | {"__future__"}
    return {DIST_NAME.get(n, n).lower().replace("_", "-") for n in names}


def _root_requirements() -> Path | None:
    for parent in APP_DIR.parents:
        candidate = parent / "requirements.txt"
        if candidate.exists() and "langgraph-cli" in candidate.read_text():
            return candidate
    return None


# --- langgraph.json ---------------------------------------------------------


def test_dependencies_install_this_folder(config):
    assert "." in config.get("dependencies", []), '"dependencies" must include "." (this folder)'


def test_python_version_matches_the_training_env(config):
    assert config.get("python_version") == "3.12", "pin python_version to 3.12 (same as gen_ai; default is 3.11)"


def test_graph_id_points_at_the_factory(config):
    graphs = config.get("graphs", {})
    assert "novagroup_support" in graphs, 'register the graph under the id "novagroup_support"'
    file_part, _, attr = graphs["novagroup_support"].partition(":")
    assert attr, 'format is "./path/to/file.py:attribute"'
    file_path = (APP_DIR / file_part).resolve()
    assert file_path.exists(), f"{file_part} does not exist relative to langgraph.json"

    spec = importlib.util.spec_from_file_location("_graph_target", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(getattr(module, attr, None)), f"{attr!r} is not a callable in {file_part}"
    assert attr == "make_graph", "point at the factory, not at a prebuilt graph"


def test_env_file_is_wired(config):
    env = config.get("env")
    assert isinstance(env, str), '"env" must point at the env file (a path string)'
    env_path = (APP_DIR / env).resolve()
    assert env_path.exists(), f"{env} not found next to langgraph.json"
    assert APP_DIR in env_path.parents, "keep the env file inside the app folder"


# --- requirements.txt -------------------------------------------------------


def test_requirements_cover_every_import():
    pins = _pins(APP_DIR / "requirements.txt")
    missing = _third_party_imports() - set(pins)
    assert not missing, f"imported by the graph but not in requirements.txt: {sorted(missing)}"


def test_requirements_cover_runtime_only_dependencies():
    pins = _pins(APP_DIR / "requirements.txt")
    missing = RUNTIME_ONLY - set(pins)
    assert not missing, (
        f"never imported by name but needed at runtime: {sorted(missing)} "
        '(hint: create_agent(model="bedrock:...") )'
    )


def test_requirements_match_the_training_pins():
    root = _root_requirements()
    if root is None:
        pytest.skip("repository-root requirements.txt not found")
    root_pins = _pins(root, strict=False)
    mismatched = {
        name: (version, root_pins[name])
        for name, version in _pins(APP_DIR / "requirements.txt").items()
        if name in root_pins and root_pins[name] != version
    }
    assert not mismatched, f"pins differ from {root} (yours, root): {mismatched}"
