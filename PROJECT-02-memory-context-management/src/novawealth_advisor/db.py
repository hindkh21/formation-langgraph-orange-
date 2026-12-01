"""Postgres-backed persistence: short-term (checkpointer) vs long-term (store).

Two different LangGraph primitives, two different jobs — don't conflate them:

- A **checkpointer** (`PostgresSaver`) persists a single conversation
  thread's full state (messages, custom state fields...), keyed by
  `thread_id`. This is NovaWealth's "short-term" memory: it's what lets a
  client scroll back up in *today's* chat, or resume it after a page reload,
  but it's still scoped to one thread.
- A **store** (`PostgresStore`) persists arbitrary namespaced key/value data
  that is NOT tied to any one thread. This is NovaWealth's "long-term"
  memory: a client's risk profile, written once, must be readable from a
  brand-new thread weeks later — a checkpointer alone cannot do that, since
  a new thread means a fresh (empty) checkpoint.

Both `PostgresSaver.from_conn_string(...)` and `PostgresStore.from_conn_string(...)`
are context managers (they hold a live connection pool), and both need
`.setup()` called once before first use (creates the Postgres tables /
migrations — safe to call again on every startup, it's idempotent). We wrap
each in our own `@contextmanager` so callers get an already-initialized,
ready-to-use object with one `with` statement.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore


def get_database_url() -> str:
    """Read the Postgres connection string from the environment.

    Matches `docker-compose.yml` as shipped. Raises a clear error instead of
    a cryptic connection failure if `DATABASE_URL` isn't set.
    """
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Check my_key.env wasn't deleted, "
            "then run `docker compose up -d db` before starting the advisor."
        )
    return url


@contextmanager
def get_checkpointer(conn_string: str) -> Generator[PostgresSaver, None, None]:
    """Yield an initialized short-term (per-thread) checkpointer.

    Provided as your reference — `get_store` below follows the exact same
    shape. Usage: `with get_checkpointer(url) as checkpointer: ...`.
    """
    with PostgresSaver.from_conn_string(conn_string) as checkpointer:
        checkpointer.setup()
        yield checkpointer


@contextmanager
def get_store(conn_string: str) -> Generator[PostgresStore, None, None]:
    """Yield an initialized long-term (cross-session) store.

    # TODO: follow the same pattern as `get_checkpointer` above, but for
    # `PostgresStore` (see `langgraph.store.postgres`). Don't forget to
    # call `.setup()` — skipping it is the #1 cause of "relation ... does
    # not exist" errors the first time you run this.
    """
    with PostgresStore.from_conn_string(conn_string) as store:
        store.setup()
        yield store
   