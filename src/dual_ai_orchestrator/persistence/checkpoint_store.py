"""Atomic checkpoint write + crash-recovery read (spec task 3.1).

This module is the load-bearing persistence boundary for Requirement 24 (运行
持久化与恢复) and the承重 guarantee behind **Property 15 (检查点原子性)**. It
**reuses** the existing connection and tables created by
:mod:`dual_ai_orchestrator.persistence.schema` - it never issues DDL and never
recreates the schema.

Design stance (design.md "决策 2" / "SQLite 表设计"):

* **All-or-nothing write (R24.1).** :meth:`CheckpointStore.commit_cycle`
  persists, **inside a single SQLite transaction** (explicit ``BEGIN`` ...
  ``COMMIT``), the Work_Session state, the Run_Log entries, the ``events`` of
  the cycle (including every event the four Ledger projection views need), the
  current Artifact, and finally one ``is_complete=1`` ``checkpoints`` row. Either
  the whole set commits, or - on any error - the transaction is rolled back and
  a :class:`CheckpointWriteError` is raised (R24.2). Because the completeness
  marker (``is_complete=1``) lands in the *same* transaction as the data, a
  crash mid-write can never leave a complete-but-partial checkpoint behind
  (R24.3 / Property 15).

* **Recovery reads only complete checkpoints (R24.3 / R24.4).**
  :meth:`CheckpointStore.recover` reads strictly the latest ``is_complete=1``
  checkpoint and rehydrates the Work_Session state, Run_Log and the four Ledger
  projections from it. Partially-written data (which, given the atomic write,
  cannot have ``is_complete=1``) is never observed.

* **No checkpoint => unrecovered (R24.5).** When a session has no complete
  checkpoint, :meth:`CheckpointStore.recover` returns a result with
  ``recovered=False`` and a human-readable ``message`` while leaving the
  Work_Session in its un-recovered state (it performs no writes).

The caller owns the :class:`sqlite3.Connection` lifecycle; this store does not
open or close it.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field

from dual_ai_orchestrator.common.models import (
    Artifact,
    CheckpointRef,
    Event,
    WorkSession,
)

# ---------------------------------------------------------------------------
# events insert surface.
#
# The canonical definition lives in ``event_store`` (which commits per append).
# A checkpoint must write its events inside the *shared* cycle transaction, so
# it cannot route through ``EventStore.append``. We mirror the exact column
# order and serialization here so the two write paths stay byte-compatible.
# ---------------------------------------------------------------------------
_EVENT_COLUMNS = (
    "event_id",
    "project_id",
    "task_id",
    "event_type",
    "payload_json",
    "created_at",
    "actor_type",
    "actor_id",
    "constitution_version",
    "correlation_id",
    "causation_id",
)

_EVENT_INSERT_SQL = (
    "INSERT INTO events ("
    + ", ".join(_EVENT_COLUMNS)
    + ") VALUES ("
    + ", ".join("?" for _ in _EVENT_COLUMNS)
    + ")"
)

# View name -> the projection read during recovery (R24.4 四类 Ledger).
_LEDGER_VIEWS = (
    "decision_ledger",
    "experiment_ledger",
    "incident_ledger",
    "cost_ledger",
)


def _dt_to_text(dt: datetime) -> str:
    """Serialize a datetime to ISO-8601 text with millisecond precision."""
    return dt.isoformat(timespec="milliseconds")


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Input / output value objects
# ---------------------------------------------------------------------------


class RunLogEntry(BaseModel):
    """One Run_Log row to persist within a cycle checkpoint (R22.1 millisecond).

    All fields except the timestamp are optional/nullable, mirroring the
    ``run_log`` table. ``ts_ms`` defaults to the write time when unset.
    """

    model_config = ConfigDict(frozen=True)

    role_source: str | None = None
    entry_type: str | None = None
    content: str | None = None
    prev_state: str | None = None
    new_state: str | None = None
    ts_ms: str | None = None


class RecoveryResult(BaseModel):
    """Outcome of a crash-recovery read for a Work_Session (R24.3/R24.4/R24.5).

    On success ``recovered`` is ``True`` and ``checkpoint`` / ``session`` /
    ``run_log`` / the four Ledger lists are populated from the latest complete
    checkpoint. When no complete checkpoint exists, ``recovered`` is ``False``,
    ``message`` explains the situation and everything else is empty - the
    Work_Session remains un-recovered (R24.5).
    """

    model_config = ConfigDict(frozen=True)

    recovered: bool
    message: str
    checkpoint: CheckpointRef | None = None
    session: WorkSession | None = None
    snapshot: dict | None = None
    run_log: tuple[dict, ...] = ()
    decision_ledger: tuple[dict, ...] = ()
    experiment_ledger: tuple[dict, ...] = ()
    incident_ledger: tuple[dict, ...] = ()
    cost_ledger: tuple[dict, ...] = ()


class CheckpointWriteError(RuntimeError):
    """Raised when an atomic checkpoint write fails (R24.2).

    Signals that the cycle was *not* persisted: the transaction was rolled back,
    the previous successful checkpoint is intact and no partial data survives.
    """


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class CheckpointStore:
    """Atomic checkpoint writer + crash-recovery reader over an open connection.

    Reuses the existing schema; issues no DDL.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # -- write path (R24.1 / R24.2) -----------------------------------------
    def commit_cycle(
        self,
        *,
        session: WorkSession,
        cycle_seq: int,
        events: list[Event] | tuple[Event, ...] = (),
        run_log: list[RunLogEntry] | tuple[RunLogEntry, ...] = (),
        artifact: Artifact | None = None,
        checkpoint_id: str | None = None,
        snapshot: dict | None = None,
        created_at: datetime | None = None,
    ) -> CheckpointRef:
        """Persist a completed cycle as one all-or-nothing checkpoint (R24.1).

        Inside a single transaction this writes the Work_Session state, every
        Run_Log entry, every Event (including the events the Ledger views
        project), the current Artifact (if any) and a final ``is_complete=1``
        checkpoint row. On any failure the transaction is rolled back and a
        :class:`CheckpointWriteError` is raised, leaving the previous successful
        checkpoint intact and discarding all partial writes (R24.2).
        """
        ckpt_id = checkpoint_id or uuid.uuid4().hex
        ts = created_at or _now()
        ts_text = _dt_to_text(ts)
        snap = snapshot if snapshot is not None else self._default_snapshot(
            session, cycle_seq
        )

        conn = self._conn
        try:
            conn.execute("BEGIN")
            self._write_session(conn, session, ts_text)
            self._write_run_log(conn, session.session_id, run_log, ts_text)
            self._write_events(conn, events)
            if artifact is not None:
                self._write_artifact(conn, artifact)
            # The completeness marker lands LAST, in the SAME transaction, so a
            # crash before COMMIT can never leave is_complete=1 + partial data.
            conn.execute(
                """
                INSERT INTO checkpoints
                    (checkpoint_id, session_id, cycle_seq, snapshot, created_at, is_complete)
                VALUES (?, ?, ?, ?, ?, 1)
                """,
                (
                    ckpt_id,
                    session.session_id,
                    cycle_seq,
                    json.dumps(snap, ensure_ascii=False, sort_keys=True),
                    ts_text,
                ),
            )
            conn.commit()
        except Exception as exc:  # noqa: BLE001 - re-raised as a typed error below
            # All-or-nothing: discard the partial write, keep prior checkpoint.
            conn.rollback()
            raise CheckpointWriteError(
                f"atomic checkpoint write failed for session "
                f"{session.session_id!r} cycle {cycle_seq}: {exc}"
            ) from exc

        return CheckpointRef(
            checkpoint_id=ckpt_id,
            session_id=session.session_id,
            cycle_seq=cycle_seq,
        )

    # -- recovery read path (R24.3 / R24.4 / R24.5) -------------------------
    def load_latest_checkpoint(self, session_id: str) -> CheckpointRef | None:
        """Return the latest ``is_complete=1`` checkpoint, or ``None`` (R24.3).

        Incomplete / partially-written checkpoints are never returned.
        """
        row = self._conn.execute(
            """
            SELECT checkpoint_id, session_id, cycle_seq
            FROM checkpoints
            WHERE session_id = ? AND is_complete = 1
            ORDER BY cycle_seq DESC, rowid DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return CheckpointRef(
            checkpoint_id=row["checkpoint_id"],
            session_id=row["session_id"],
            cycle_seq=row["cycle_seq"],
        )

    def recover(self, session_id: str) -> RecoveryResult:
        """Rehydrate a Work_Session from its latest complete checkpoint.

        Reads strictly the latest ``is_complete=1`` checkpoint and loads the
        Work_Session state, Run_Log and the four Ledger projections (R24.4).
        When no complete checkpoint exists, returns ``recovered=False`` with a
        message and performs no writes, leaving the session un-recovered
        (R24.5).
        """
        ckpt_row = self._conn.execute(
            """
            SELECT checkpoint_id, session_id, cycle_seq, snapshot, created_at
            FROM checkpoints
            WHERE session_id = ? AND is_complete = 1
            ORDER BY cycle_seq DESC, rowid DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()

        if ckpt_row is None:
            return RecoveryResult(
                recovered=False,
                message=(
                    f"No persisted checkpoint found for session {session_id!r}; "
                    f"Work_Session remains unrecovered."
                ),
            )

        session = self._load_session(session_id)
        if session is None:
            # The checkpoint exists but its session row is unreadable: treat as
            # a load failure and keep the session unrecovered (R24.5).
            return RecoveryResult(
                recovered=False,
                message=(
                    f"Checkpoint {ckpt_row['checkpoint_id']!r} found but the "
                    f"Work_Session state for {session_id!r} could not be loaded; "
                    f"Work_Session remains unrecovered."
                ),
            )

        checkpoint = CheckpointRef(
            checkpoint_id=ckpt_row["checkpoint_id"],
            session_id=ckpt_row["session_id"],
            cycle_seq=ckpt_row["cycle_seq"],
        )
        ledgers = self._load_ledgers(session.project_id)
        return RecoveryResult(
            recovered=True,
            message=(
                f"Recovered session {session_id!r} from checkpoint "
                f"{checkpoint.checkpoint_id!r} at cycle {checkpoint.cycle_seq}."
            ),
            checkpoint=checkpoint,
            session=session,
            snapshot=self._parse_snapshot(ckpt_row["snapshot"]),
            run_log=self._load_run_log(session_id),
            decision_ledger=ledgers["decision_ledger"],
            experiment_ledger=ledgers["experiment_ledger"],
            incident_ledger=ledgers["incident_ledger"],
            cost_ledger=ledgers["cost_ledger"],
        )

    # -- internal write helpers --------------------------------------------
    @staticmethod
    def _write_session(
        conn: sqlite3.Connection, session: WorkSession, ts_text: str
    ) -> None:
        conn.execute(
            """
            INSERT INTO work_sessions
                (session_id, project_id, status, completed_cycles, iteration_limit, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                project_id = excluded.project_id,
                status = excluded.status,
                completed_cycles = excluded.completed_cycles,
                iteration_limit = excluded.iteration_limit,
                updated_at = excluded.updated_at
            """,
            (
                session.session_id,
                session.project_id,
                session.status,
                session.completed_cycles,
                session.iteration_limit,
                ts_text,
            ),
        )

    @staticmethod
    def _write_run_log(
        conn: sqlite3.Connection,
        session_id: str,
        run_log: list[RunLogEntry] | tuple[RunLogEntry, ...],
        ts_text: str,
    ) -> None:
        for entry in run_log:
            conn.execute(
                """
                INSERT INTO run_log
                    (session_id, role_source, entry_type, content, prev_state, new_state, ts_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    entry.role_source,
                    entry.entry_type,
                    entry.content,
                    entry.prev_state,
                    entry.new_state,
                    entry.ts_ms or ts_text,
                ),
            )

    @staticmethod
    def _write_events(
        conn: sqlite3.Connection, events: list[Event] | tuple[Event, ...]
    ) -> None:
        for event in events:
            conn.execute(
                _EVENT_INSERT_SQL,
                (
                    event.event_id,
                    event.project_id,
                    event.task_id,
                    event.event_type.value,
                    json.dumps(
                        event.payload_json, ensure_ascii=False, sort_keys=True
                    ),
                    _dt_to_text(event.created_at),
                    event.actor_type,
                    event.actor_id,
                    event.constitution_version,
                    event.correlation_id,
                    event.causation_id,
                ),
            )

    @staticmethod
    def _write_artifact(conn: sqlite3.Connection, artifact: Artifact) -> None:
        conn.execute(
            """
            INSERT INTO artifacts (artifact_id, version, cycle_seq, content, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(artifact_id, version) DO UPDATE SET
                cycle_seq = excluded.cycle_seq,
                content = excluded.content,
                created_at = excluded.created_at
            """,
            (
                artifact.artifact_id,
                artifact.version,
                artifact.cycle_seq,
                artifact.content,
                _dt_to_text(artifact.created_at),
            ),
        )

    @staticmethod
    def _default_snapshot(session: WorkSession, cycle_seq: int) -> dict:
        return {
            "session_id": session.session_id,
            "project_id": session.project_id,
            "status": session.status,
            "completed_cycles": session.completed_cycles,
            "iteration_limit": session.iteration_limit,
            "cycle_seq": cycle_seq,
        }

    # -- internal read helpers ---------------------------------------------
    def _load_session(self, session_id: str) -> WorkSession | None:
        row = self._conn.execute(
            """
            SELECT session_id, project_id, status, completed_cycles, iteration_limit
            FROM work_sessions WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return WorkSession(
            session_id=row["session_id"],
            project_id=row["project_id"],
            status=row["status"],
            completed_cycles=row["completed_cycles"],
            iteration_limit=row["iteration_limit"],
        )

    def _load_run_log(self, session_id: str) -> tuple[dict, ...]:
        rows = self._conn.execute(
            """
            SELECT seq, session_id, role_source, entry_type, content,
                   prev_state, new_state, ts_ms
            FROM run_log WHERE session_id = ? ORDER BY seq
            """,
            (session_id,),
        ).fetchall()
        return tuple(dict(row) for row in rows)

    def _load_ledgers(self, project_id: str) -> dict[str, tuple[dict, ...]]:
        ledgers: dict[str, tuple[dict, ...]] = {}
        for view in _LEDGER_VIEWS:
            # Scope the project-wide projection to this project's events by
            # joining the view back to ``events`` (the views omit project_id).
            rows = self._conn.execute(
                f"""
                SELECT v.* FROM {view} AS v
                JOIN events AS e ON e.event_id = v.event_id
                WHERE e.project_id = ?
                ORDER BY v.created_at, v.event_id
                """,
                (project_id,),
            ).fetchall()
            ledgers[view] = tuple(dict(row) for row in rows)
        return ledgers

    @staticmethod
    def _parse_snapshot(raw: str | None) -> dict | None:
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return None


__all__ = [
    "CheckpointStore",
    "CheckpointWriteError",
    "RunLogEntry",
    "RecoveryResult",
]
