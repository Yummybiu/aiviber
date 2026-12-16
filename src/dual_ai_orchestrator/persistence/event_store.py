"""Append-only :class:`EventStore` over the unified ``events`` table (task 2.2).

The ``events`` table created in :mod:`dual_ai_orchestrator.persistence.schema` is
the single writable state-sink of the platform (Req 33). This module provides
the load-bearing write surface on top of it:

* :meth:`EventStore.append` - append an immutable :class:`Event` carrying its
  full provenance fields (``actor_type`` / ``actor_id`` /
  ``constitution_version`` / ``correlation_id`` / ``causation_id``). Events are
  never modified or deleted (R33.1, R33.3).
* :meth:`EventStore.append_correction` - corrections are *only* appended as new
  ``CORRECTION_APPENDED`` events referencing the target event; the original
  record is left untouched (R33.3, R19.6).

If a write fails, the transaction is rolled back and an :class:`EventWriteError`
is raised so the caller does **not** apply the corresponding state change and
the database is left in its prior consistent state (R33.7).

* :meth:`EventStore.query` - multi-dimensional retrieval over the stream by
  ``event_type`` / time window / ``project_id`` / ``task_id`` /
  ``correlation_id`` (any combination), with deterministic ordering (R33.6).
  This is a pure read and never touches the append-only write path.

The four Ledger projections (R33.4) are implemented in
:mod:`dual_ai_orchestrator.persistence.ledger_projection` (task 2.4); that
module's :meth:`LedgerProjection.query` covers the ledger-side retrieval of
R19.7.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from dual_ai_orchestrator.common.models import Event, EventType

# Columns of the ``events`` table, in insert order.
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

_INSERT_SQL = (
    "INSERT INTO events ("
    + ", ".join(_EVENT_COLUMNS)
    + ") VALUES ("
    + ", ".join("?" for _ in _EVENT_COLUMNS)
    + ")"
)


class EventWriteError(RuntimeError):
    """Raised when appending an Event fails.

    Signals that the corresponding state change MUST NOT be applied; the
    database is left in its prior consistent state (R33.7).
    """


def _dt_to_text(dt: datetime) -> str:
    """Serialize a datetime to ISO-8601 text with millisecond precision."""
    return dt.isoformat(timespec="milliseconds")


def _text_to_dt(text: str) -> datetime:
    """Parse ISO-8601 text (millisecond precision) back to a datetime."""
    # Python 3.11+ ``fromisoformat`` accepts a trailing 'Z'.
    return datetime.fromisoformat(text)


class EventStore:
    """Append-only writer over the unified ``events`` table (Req 33).

    The caller owns the :class:`sqlite3.Connection` lifecycle; the store does
    not open or close it.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # -- write path ----------------------------------------------------------
    def append(self, event: Event) -> Event:
        """Append an immutable :class:`Event` to the event stream.

        Returns the same ``event`` on success. On any write failure the
        transaction is rolled back and :class:`EventWriteError` is raised,
        leaving the stream unchanged (R33.7). Events are never mutated or
        deleted afterwards (R33.3).
        """
        return self._insert(event)

    def append_correction(
        self,
        target_event_id: str,
        correction: dict,
        *,
        actor_type: str = "control_plane",
        actor_id: str = "control_plane",
    ) -> Event:
        """Append a ``CORRECTION_APPENDED`` event correcting an existing one.

        The original ``target_event_id`` record is never modified or deleted;
        the correction is appended as a brand-new event that references the
        target via both ``payload_json['target_event_id']`` and ``causation_id``
        (R33.3, R33.5, R19.6). Provenance fields (``project_id`` / ``task_id`` /
        ``constitution_version`` / ``correlation_id``) are inherited from the
        target so the correction stays on the same audit/causal chain.
        """
        target = self.get(target_event_id)
        if target is None:
            raise LookupError(f"target event not found: {target_event_id!r}")

        correction_event = Event(
            event_id=uuid.uuid4().hex,
            project_id=target.project_id,
            task_id=target.task_id,
            event_type=EventType.CORRECTION_APPENDED,
            payload_json={
                "target_event_id": target_event_id,
                "correction": correction,
            },
            created_at=datetime.now(timezone.utc),
            actor_type=actor_type,  # type: ignore[arg-type]
            actor_id=actor_id,
            constitution_version=target.constitution_version,
            correlation_id=target.correlation_id,
            causation_id=target_event_id,
        )
        return self._insert(correction_event)

    # -- minimal reads -------------------------------------------------------
    def get(self, event_id: str) -> Event | None:
        """Fetch a single Event by id, or ``None`` if absent."""
        row = self._conn.execute(
            "SELECT * FROM events WHERE event_id = ?", (event_id,)
        ).fetchone()
        return self._row_to_event(row) if row is not None else None

    def query(
        self,
        *,
        event_type: EventType | None = None,
        project_id: str | None = None,
        task_id: str | None = None,
        correlation_id: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[Event]:
        """Multi-dimensional retrieval over the event stream (R33.6).

        Filters by ``event_type``, time window, ``project_id``, ``task_id`` and
        ``correlation_id`` in any combination. Each filter left as ``None``
        imposes no constraint, so calling with no arguments returns the full
        stream. The time window is inclusive on both ends.

        Results are ordered deterministically by ``(created_at, event_id)`` so
        the returned set is reproducible regardless of physical insert order
        (R33.6: returns exactly the Events matching the condition).

        This is a pure read; it never mutates the append-only stream (R33.3).
        """
        sql = "SELECT * FROM events"
        clauses: list[str] = []
        params: list[object] = []

        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type.value)
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if task_id is not None:
            clauses.append("task_id = ?")
            params.append(task_id)
        if correlation_id is not None:
            clauses.append("correlation_id = ?")
            params.append(correlation_id)
        if start_time is not None:
            clauses.append("created_at >= ?")
            params.append(_dt_to_text(start_time))
        if end_time is not None:
            clauses.append("created_at <= ?")
            params.append(_dt_to_text(end_time))

        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at ASC, event_id ASC"

        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_event(row) for row in rows]

    def append_in_tx(self, event: Event) -> Event:
        """Append an Event **without** managing the transaction itself.

        Unlike :meth:`append`, this neither commits nor rolls back: the caller
        owns an open transaction (e.g. a ``BEGIN IMMEDIATE`` block) and is
        responsible for the final ``COMMIT`` / ``ROLLBACK``. This lets a
        control-plane component persist a domain row *and* its audit Event
        atomically in a single transaction (e.g. Budget_Reservation + the
        ``MODEL_CALL_RESERVED`` event, Req 27). On a write failure an
        :class:`EventWriteError` is raised so the caller can roll back the whole
        transaction (R33.7); the event row is never mutated afterwards (R33.3).
        """
        try:
            self._conn.execute(_INSERT_SQL, self._params(event))
        except sqlite3.Error as exc:
            raise EventWriteError(
                f"failed to append event {event.event_id!r}: {exc}"
            ) from exc
        return event

    # -- internals -----------------------------------------------------------
    @staticmethod
    def _params(event: Event) -> tuple:
        return (
            event.event_id,
            event.project_id,
            event.task_id,
            event.event_type.value,
            json.dumps(event.payload_json, ensure_ascii=False, sort_keys=True),
            _dt_to_text(event.created_at),
            event.actor_type,
            event.actor_id,
            event.constitution_version,
            event.correlation_id,
            event.causation_id,
        )

    def _insert(self, event: Event) -> Event:
        try:
            self._conn.execute(_INSERT_SQL, self._params(event))
            self._conn.commit()
        except sqlite3.Error as exc:
            # Leave the stream in its prior consistent state (R33.7): no partial
            # write survives, and the caller learns the append failed.
            self._conn.rollback()
            raise EventWriteError(
                f"failed to append event {event.event_id!r}: {exc}"
            ) from exc
        return event

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        return Event(
            event_id=row["event_id"],
            project_id=row["project_id"],
            task_id=row["task_id"],
            event_type=EventType(row["event_type"]),
            payload_json=json.loads(row["payload_json"]),
            created_at=_text_to_dt(row["created_at"]),
            actor_type=row["actor_type"],
            actor_id=row["actor_id"],
            constitution_version=row["constitution_version"],
            correlation_id=row["correlation_id"],
            causation_id=row["causation_id"],
        )


__all__ = ["EventStore", "EventWriteError"]
