"""The allow-list: the single source of truth for "which company data can
the agent ever see". Used by BOTH `mcp_server.py` (what it serves) and
`sandbox.py` (what it mounts into the container) - one guard, enforced at
every call site that touches the filesystem, not copy-pasted logic that can
drift out of sync.

`data/company_datasets/` holds what's allowed. `data/untrusted/` holds a
decoy file representing everything else on the shared drive - nothing in
this package should ever construct a path that could reach it. That's
exactly the bug this module exists to prevent: building a filesystem path
directly from a user- or model-supplied string.
"""

from __future__ import annotations

from pathlib import Path

DATA_DIR = (Path(__file__).resolve().parents[2] / "data" / "company_datasets").resolve()

# name -> filename. The filename is fixed and known-safe; `name` (which may
# come from the model) is only ever used as a dict KEY, never concatenated
# into a path. That distinction is the whole defense.
ALLOWED_DATASETS: dict[str, str] = {
    "sales_novatech": "sales_novatech.csv",
    "inventory_novahome": "inventory_novahome.csv",
}


def resolve_dataset_path(name: str) -> Path:
    """Return the filesystem path for an allow-listed dataset `name`.

    Raises `ValueError` for anything not explicitly allow-listed - including
    path-traversal attempts (`"../../etc/passwd"`), absolute paths, or
    simply an unknown dataset name. Never used to grant access to anything
    outside `DATA_DIR`.
    """
    # 1. Allow-list check. `name` is only ever used as a dict key.
    #    The isinstance check also rejects non-string input (None, list...)
    #    with a clean ValueError instead of a confusing TypeError.
    if not isinstance(name, str) or name not in ALLOWED_DATASETS:
        allowed = ", ".join(sorted(ALLOWED_DATASETS))
        raise ValueError(
            f"Unknown dataset {name!r}. Allowed datasets: {allowed}"
        )

    # 2. Build the path from the FIXED filename, never from `name`.
    path = (DATA_DIR / ALLOWED_DATASETS[name]).resolve()

    # 3. Defense in depth: even a malformed allow-list entry
    #    (e.g. "../secret.csv") cannot escape DATA_DIR.
    if not path.is_relative_to(DATA_DIR):
        raise ValueError(
            f"Dataset {name!r} resolves outside the allowed data directory."
        )

    return path