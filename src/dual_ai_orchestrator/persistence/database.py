"""Database connection and initialization (spec task 2.1).

Provides a single ``init_db`` / ``connect`` surface that returns a fully
configured :class:`sqlite3.Connection`:

* **WAL** journal mode (R24 atomic checkpoints, R19.6 append-only durability).
* **Foreign keys** enforcement on.
* :class:`sqlite3.Row` row factory for ergonomic, name-based access.

``init_db`` additionally applies the idempotent schema (tables, indexes, the
append-only ``events`` immutability triggers, and the four read-only Ledger
projection views). It is safe to call repeatedly against the same database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from dual_ai_orchestrator.persistence.schema import SCHEMA_SQL

# In-memory default keeps unit tests dependency-free; pass a path for durability.
DEFAULT_DB_PATH = ":memory:"


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a configured SQLite connection.

    Enables WAL journaling and foreign-key enforcement and installs a
    :class:`sqlite3.Row` row factory. WAL is a persistent, file-level setting;
    for the ``:memory:`` database SQLite reports ``memory`` journal mode (WAL is
    not applicable to in-memory databases), so durable callers should pass a
    real file path.
    """
    path = str(db_path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    # WAL improves crash-safety/concurrency and underpins atomic checkpoints.
    conn.execute("PRAGMA journal_mode=WAL;")
    # Honor declared foreign-key relationships.
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create the full schema idempotently on an existing connection.

    Uses ``executescript`` over :data:`SCHEMA_SQL`, whose statements all use
    ``IF NOT EXISTS`` so this is safe to run on a fresh or already-initialized
    database.
    """
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a configured connection and ensure the schema exists.

    Returns the ready-to-use connection. The caller owns the connection and is
    responsible for closing it.
    """
    conn = connect(db_path)
    apply_schema(conn)
    return conn


__all__ = ["connect", "apply_schema", "init_db", "DEFAULT_DB_PATH"]
