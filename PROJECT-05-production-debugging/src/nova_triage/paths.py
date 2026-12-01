"""Locate the project's `data/` directory — ✅ PROVIDED.

Resolved by walking up from this file until a `data/incidents.json` is
found, so it works whether the package is imported from `src/` or from
`facilitator/solution/` (one level deeper).
"""

from __future__ import annotations

from pathlib import Path


def _find_data_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "data"
        if (candidate / "incidents.json").exists():
            return candidate
    raise FileNotFoundError("could not locate the project's data/ directory")


DATA_DIR = _find_data_dir()
