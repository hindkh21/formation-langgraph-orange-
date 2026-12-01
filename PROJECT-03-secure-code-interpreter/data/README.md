# Data layout — this split IS the security boundary

- **`company_datasets/`** — the only files the MCP server is allowed to serve
  (see `datasets.py`'s `ALLOWED_DATASETS`). Mock NovaGroup exports.
- **`untrusted/confidential_payroll.csv`** — a decoy (fake data — do not be
  alarmed by the column names). Represents "the rest of the shared drive"
  that a careless implementation might accidentally expose. Nothing in
  `src/` should ever read this path. `tests/test_mcp_server.py` and
  `tests/test_sandbox.py` actively try to reach it and assert they can't —
  that's the actual security property being graded, not just "the code
  looks like it restricts access."
