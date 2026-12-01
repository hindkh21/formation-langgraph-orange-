"""Locate the project's `data/` directory — ✅ PROVIDED.

Walks up from this file until it finds `data/kb.json`, so it works whether
the package is imported from `src/` or from `facilitator/solution/`.
"""

from __future__ import annotations

from pathlib import Path


def _find_data_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "data"
        if (candidate / "kb.json").exists():
            return candidate
    raise FileNotFoundError("could not locate the project's data/ directory")


DATA_DIR = _find_data_dir()
