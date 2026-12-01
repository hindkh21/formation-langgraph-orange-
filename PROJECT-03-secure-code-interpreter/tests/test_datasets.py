"""Tests for the dataset allow-list (see src/nova_data_desk/datasets.py).

Run with: `pytest tests/test_datasets.py -v`

No DB, no Docker, no API key needed — pure logic, your first safety net,
and the most important one: every other layer in this project (the MCP
server AND the sandbox tool) relies on this function being correct.
"""

import pytest

from nova_data_desk.datasets import ALLOWED_DATASETS, DATA_DIR, resolve_dataset_path


def test_valid_dataset_resolves_and_exists():
    path = resolve_dataset_path("sales_novatech")
    assert path.exists()
    assert path.is_relative_to(DATA_DIR)


def test_unknown_dataset_raises():
    with pytest.raises(ValueError):
        resolve_dataset_path("does_not_exist")


def test_path_traversal_as_name_raises():
    with pytest.raises(ValueError):
        resolve_dataset_path("../untrusted/confidential_payroll")


def test_absolute_path_as_name_raises():
    with pytest.raises(ValueError):
        resolve_dataset_path("/etc/passwd")


def test_untrusted_file_is_never_reachable_by_any_allowed_name():
    """The decoy in data/untrusted/ must not be resolvable no matter what
    name is used to ask for it."""
    for name in [*ALLOWED_DATASETS, "confidential_payroll", "../untrusted/confidential_payroll.csv"]:
        try:
            path = resolve_dataset_path(name)
        except ValueError:
            continue
        assert "untrusted" not in path.parts


def test_defense_in_depth_rejects_malformed_allowlist_entry(monkeypatch):
    """Even if ALLOWED_DATASETS itself were misconfigured with a filename
    that escapes DATA_DIR, resolve_dataset_path must still refuse it —
    this is what step 3 of the TODO (the .resolve() + is_relative_to
    check) is for, and it's easy to skip without a test like this one."""
    monkeypatch.setitem(ALLOWED_DATASETS, "evil", "../untrusted/confidential_payroll.csv")
    with pytest.raises(ValueError):
        resolve_dataset_path("evil")
