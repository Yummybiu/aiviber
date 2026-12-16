"""Unit tests for the SQLite persistence schema (spec task 2.1).

Covers, against a real on-disk SQLite database:

* every table / index / view / trigger from the design schema exists;
* WAL journaling is enabled;
* the append-only ``events`` triggers actually block UPDATE and DELETE (R33.3);
* the ``ux_one_active_lease`` and ``ux_side_effect_once`` unique constraints
  are enforced;
* ``apply_schema`` / ``init_db`` are idempotent (safe to run twice).
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.persistence import (
    INDEX_NAMES,
    TABLE_NAMES,
    TRIGGER_NAMES,
    VIEW_NAMES,
    apply_schema,
    connect,
    init_db,
)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    """A freshly initialized file-backed database (WAL needs a real file)."""
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


def _names(conn: sqlite3.Connection, kind: str) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = ?", (kind,)
    ).fetchall()
    return {r["name"] for r in rows}


# --- Existence checks --------------------------------------------------------
def test_all_tables_exist(db: sqlite3.Connection) -> None:
    existing = _names(db, "table")
    assert set(TABLE_NAMES) <= existing


def test_all_indexes_exist(db: sqlite3.Connection) -> None:
    existing = _names(db, "index")
    assert set(INDEX_NAMES) <= existing


def test_all_views_exist(db: sqlite3.Connection) -> None:
    existing = _names(db, "view")
    assert set(VIEW_NAMES) <= existing


def test_all_triggers_exist(db: sqlite3.Connection) -> None:
    existing = _names(db, "trigger")
    assert set(TRIGGER_NAMES) <= existing


def test_ledger_views_are_queryable(db: sqlite3.Connection) -> None:
    # Empty projections must still be valid, selectable views.
    for view in VIEW_NAMES:
        assert db.execute(f"SELECT * FROM {view}").fetchall() == []


# --- WAL ---------------------------------------------------------------------
def test_wal_enabled(db: sqlite3.Connection) -> None:
    mode = db.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode.lower() == "wal"


def test_foreign_keys_enabled(db: sqlite3.Connection) -> None:
    assert db.execute("PRAGMA foreign_keys;").fetchone()[0] == 1


# --- events append-only immutability (R33.3) --------------------------------
def _insert_event(conn: sqlite3.Connection, event_id: str = "e1") -> None:
    conn.execute(
        """
        INSERT INTO events (event_id, project_id, task_id, event_type, payload_json,
                            created_at, actor_type, actor_id, constitution_version,
                            correlation_id, causation_id)
        VALUES (?, 'p1', 't1', 'DECISION_REQUESTED', '{}', '2024-01-01T00:00:00.000Z',
                'control_plane', 'cp', 1, 'corr1', NULL)
        """,
        (event_id,),
    )
    conn.commit()


def test_events_insert_allowed(db: sqlite3.Connection) -> None:
    _insert_event(db)
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1


def test_events_update_is_blocked(db: sqlite3.Connection) -> None:
    _insert_event(db)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.execute("UPDATE events SET payload_json = '{\"x\":1}' WHERE event_id = 'e1'")
    # Row is unchanged.
    assert db.execute(
        "SELECT payload_json FROM events WHERE event_id = 'e1'"
    ).fetchone()[0] == "{}"


def test_events_delete_is_blocked(db: sqlite3.Connection) -> None:
    _insert_event(db)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.execute("DELETE FROM events WHERE event_id = 'e1'")
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1


# --- Unique constraints ------------------------------------------------------
def test_ux_one_active_lease_enforced(db: sqlite3.Connection) -> None:
    db.execute(
        """INSERT INTO leases (lease_id, task_id, worker_id, lease_expire_at,
                               fencing_token, active, created_at)
           VALUES ('l1', 'task-A', 'w1', '2024-01-01T01:00:00.000Z', 1, 1,
                   '2024-01-01T00:00:00.000Z')"""
    )
    db.commit()
    # A second active lease on the same task must be rejected.
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """INSERT INTO leases (lease_id, task_id, worker_id, lease_expire_at,
                                   fencing_token, active, created_at)
               VALUES ('l2', 'task-A', 'w2', '2024-01-01T02:00:00.000Z', 2, 1,
                       '2024-01-01T00:30:00.000Z')"""
        )


def test_ux_one_active_lease_allows_inactive(db: sqlite3.Connection) -> None:
    # Once the first lease is inactive, a new active lease is permitted.
    db.execute(
        """INSERT INTO leases (lease_id, task_id, worker_id, lease_expire_at,
                               fencing_token, active, created_at)
           VALUES ('l1', 'task-B', 'w1', '2024-01-01T01:00:00.000Z', 1, 0,
                   '2024-01-01T00:00:00.000Z')"""
    )
    db.execute(
        """INSERT INTO leases (lease_id, task_id, worker_id, lease_expire_at,
                               fencing_token, active, created_at)
           VALUES ('l2', 'task-B', 'w2', '2024-01-01T02:00:00.000Z', 2, 1,
                   '2024-01-01T00:30:00.000Z')"""
    )
    db.commit()
    assert db.execute(
        "SELECT COUNT(*) FROM leases WHERE task_id = 'task-B'"
    ).fetchone()[0] == 2


def test_ux_side_effect_once_enforced(db: sqlite3.Connection) -> None:
    db.execute(
        """INSERT INTO tasks (task_id, attempt_id, idempotency_key, side_effect_level,
                              side_effect_class, result_hash, state)
           VALUES ('t1', 'a1', 'idem-1', 'L1', 'idempotent_external', 'hash1', 'RUNNING')"""
    )
    db.commit()
    # Second completed task (result_hash set) with same idempotency_key is rejected.
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """INSERT INTO tasks (task_id, attempt_id, idempotency_key, side_effect_level,
                                  side_effect_class, result_hash, state)
               VALUES ('t2', 'a1', 'idem-1', 'L1', 'idempotent_external', 'hash2', 'RUNNING')"""
        )


def test_ux_side_effect_once_allows_null_result_hash(db: sqlite3.Connection) -> None:
    # Partial-index only constrains rows with a non-null result_hash, so multiple
    # in-flight (not-yet-completed) attempts may share an idempotency_key.
    db.execute(
        """INSERT INTO tasks (task_id, attempt_id, idempotency_key, side_effect_level,
                              side_effect_class, result_hash, state)
           VALUES ('t1', 'a1', 'idem-2', 'L1', 'idempotent_external', NULL, 'PENDING')"""
    )
    db.execute(
        """INSERT INTO tasks (task_id, attempt_id, idempotency_key, side_effect_level,
                              side_effect_class, result_hash, state)
           VALUES ('t2', 'a1', 'idem-2', 'L1', 'idempotent_external', NULL, 'PENDING')"""
    )
    db.commit()
    assert db.execute(
        "SELECT COUNT(*) FROM tasks WHERE idempotency_key = 'idem-2'"
    ).fetchone()[0] == 2


# --- Idempotency of schema application --------------------------------------
def test_apply_schema_is_idempotent(db: sqlite3.Connection) -> None:
    # Running it again must not raise and must not duplicate objects.
    apply_schema(db)
    apply_schema(db)
    assert set(TABLE_NAMES) <= _names(db, "table")
    assert set(VIEW_NAMES) <= _names(db, "view")


def test_connect_then_apply_schema(tmp_path) -> None:
    conn = connect(tmp_path / "fresh.db")
    try:
        apply_schema(conn)
        assert set(TABLE_NAMES) <= _names(conn, "table")
    finally:
        conn.close()
