"""Four read-only Ledger projections + provenance traces (spec task 2.4).

Per Req 33 the unified append-only ``events`` table is the *only* writable
state-sink; the four ledgers are **read-only projections** over it, never
independent writable tables. This module provides:

* :class:`LedgerProjection.project` - projects the four ledgers
  (Decision / Experiment / Incident / Cost) out of ``events`` by ``event_type``
  (R33.4). Every returned :class:`LedgerEntry` carries the ``event_id`` of the
  underlying Event so each ledger row is traceable back to its source Event
  (R19.8 / R19.1).
* Three provenance traces (R33.5 / R19.9):
  - :meth:`trace_claim_to_artifact` - ``claim -> result_hash -> Artifact``;
  - :meth:`trace_cost_to_task` - a model-cost event -> its ``task_id``;
  - :meth:`trace_state_change_to_actor` - a state-change event ->
    ``actor_id`` + ``causation_id`` (R29.2 binds the effective actor/cause).

The ledger ``event_type`` membership here is the single Python-side source of
truth and is kept byte-for-byte consistent with the SQL ``VIEW`` definitions in
:mod:`dual_ai_orchestrator.persistence.schema`. Projection queries the
``events`` table directly (rather than the SQL views) so every ledger row
exposes the *full* provenance of its source Event uniformly.

This module is strictly read-only: it never writes to ``events`` and does not
touch :class:`EventStore`'s append semantics.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from dual_ai_orchestrator.common.models import Event, EventType
from dual_ai_orchestrator.persistence.event_store import EventStore, _text_to_dt


class LedgerType(str, Enum):
    """The four ledger projections derived from the unified event stream."""

    DECISION = "decision"
    EXPERIMENT = "experiment"
    INCIDENT = "incident"
    COST = "cost"


# Single source of truth for which ``event_type`` values feed each ledger.
# Kept exactly in sync with the SQL VIEW definitions in ``schema.py`` (R33.4).
LEDGER_EVENT_TYPES: dict[LedgerType, tuple[EventType, ...]] = {
    LedgerType.DECISION: (
        EventType.DECISION_REQUESTED,
        EventType.DECISION_APPROVED,
        EventType.EVIDENCE_REQUIRED,
        EventType.HUMAN_ESCALATED,
        EventType.CORRECTION_APPENDED,
        # R10.2: a Hallucination_Flag is recorded to the Decision_Ledger.
        EventType.HALLUCINATION_FLAGGED,
        # R18.5: deadlock trigger/release is also a decision-ledger event.
        EventType.DEADLOCK_DETECTED,
        EventType.DEADLOCK_RESOLVED,
    ),
    LedgerType.EXPERIMENT: (
        EventType.EXPERIMENT_STARTED,
        EventType.EXPERIMENT_COMPLETED,
    ),
    LedgerType.INCIDENT: (
        EventType.INCIDENT_CREATED,
        EventType.INCIDENT_RESOLVED,
        EventType.INCIDENT_DUPLICATE_SUPPRESSED,
        EventType.LEASE_EXPIRED,
        # R18.5: deadlock trigger/release is also an incident-ledger event.
        EventType.DEADLOCK_DETECTED,
        EventType.DEADLOCK_RESOLVED,
    ),
    LedgerType.COST: (
        EventType.MODEL_CALL_RESERVED,
        EventType.MODEL_CALL_SETTLED,
        EventType.BUDGET_THRESHOLD_CROSSED,
        EventType.MODEL_ROUTED,
    ),
}


@dataclass(frozen=True)
class LedgerEntry:
    """A single projected ledger row, traceable to its source Event (R19.8).

    ``event_id`` is the back-reference to the underlying immutable Event in the
    unified stream; :meth:`LedgerProjection.source_event` resolves it.
    """

    ledger_type: LedgerType
    event_id: str
    event_type: EventType
    project_id: str
    task_id: str | None
    payload: dict
    created_at: datetime
    actor_id: str
    constitution_version: int
    correlation_id: str
    causation_id: str | None


@dataclass(frozen=True)
class StateProvenance:
    """Provenance of a state change: who caused it and its causal predecessor.

    Satisfies R33.5 / R19.9: every state change is traceable to an
    ``actor_id`` and a ``causation_id``.
    """

    actor_id: str
    causation_id: str | None


class LedgerProjection:
    """Read-only projections of the four ledgers + provenance traces (Req 33).

    The caller owns the :class:`sqlite3.Connection` lifecycle. This class never
    mutates the event stream; it only reads.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._events = EventStore(conn)

    # -- projection (R33.4 / R19.8 / R19.1) ----------------------------------
    def project(
        self,
        ledger_type: LedgerType,
        *,
        project_id: str | None = None,
        task_id: str | None = None,
        correlation_id: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[LedgerEntry]:
        """Project ``ledger_type`` out of the event stream by ``event_type``.

        With no filters this returns exactly the events whose ``event_type``
        belongs to the ledger's type set (R33.4). Optional filters narrow the
        projection by project / task / correlation / time window; the time
        window is inclusive on both ends. Results are ordered deterministically
        by ``(created_at, event_id)``.
        """
        event_types = LEDGER_EVENT_TYPES[ledger_type]
        placeholders = ", ".join("?" for _ in event_types)
        sql = f"SELECT * FROM events WHERE event_type IN ({placeholders})"
        params: list[object] = [et.value for et in event_types]

        if project_id is not None:
            sql += " AND project_id = ?"
            params.append(project_id)
        if task_id is not None:
            sql += " AND task_id = ?"
            params.append(task_id)
        if correlation_id is not None:
            sql += " AND correlation_id = ?"
            params.append(correlation_id)
        if start_time is not None:
            sql += " AND created_at >= ?"
            params.append(start_time.isoformat(timespec="milliseconds"))
        if end_time is not None:
            sql += " AND created_at <= ?"
            params.append(end_time.isoformat(timespec="milliseconds"))

        sql += " ORDER BY created_at ASC, event_id ASC"

        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_entry(ledger_type, row) for row in rows]

    def source_event(self, entry: LedgerEntry) -> Event | None:
        """Resolve the underlying Event for a ledger entry (R19.8)."""
        return self._events.get(entry.event_id)

    # -- ledger retrieval entry point (R19.7) --------------------------------
    def query(
        self,
        *,
        ledger_type: LedgerType,
        task_id: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[LedgerEntry]:
        """Retrieve ledger entries by type / time range / related task (R19.7).

        This is the read contract of the design's ``LedgerRepository.query``:
        the user retrieves a ledger by its type and optionally narrows by a
        time window (inclusive on both ends) and/or a related ``task_id``;
        entries matching the condition are returned, ordered deterministically
        by ``(created_at, event_id)``.

        The full multi-dimensional projection (which also supports
        ``project_id`` / ``correlation_id``) lives in :meth:`project`; this is
        a thin, intent-revealing facade over it for the R19.7 retrieval shape,
        so the ledger retrieval is implemented once and stays consistent.
        """
        return self.project(
            ledger_type,
            task_id=task_id,
            start_time=start_time,
            end_time=end_time,
        )

    # -- provenance traces (R33.5 / R19.9) -----------------------------------
    def trace_claim_to_artifact(self, claim_id: str) -> list[str]:
        """Trace a claim to its backing Artifacts: ``claim -> result_hash -> Artifact``.

        Convention (the event stream is the source of truth):

        * A claim is recorded by an event whose payload references it via
          ``claim_id`` (or membership in a ``claim_ids`` list) and carries the
          supporting evidence hashes in ``result_hashes`` (list) and/or
          ``result_hash`` (scalar).
        * Each ``result_hash`` is linked to an Artifact by an event whose
          payload carries that ``result_hash`` together with ``artifact_id``
          (or ``artifact_ids``).

        Returns the sorted, de-duplicated list of backing ``artifact_id`` values.
        A claim with no evidence hashes - or hashes with no linked Artifact -
        yields an empty list (R30: such claims must not reach ``verified``).
        """
        result_hashes = self._result_hashes_for_claim(claim_id)
        if not result_hashes:
            return []
        return self._artifacts_for_result_hashes(result_hashes)

    def trace_cost_to_task(self, cost_event_id: str) -> str | None:
        """Trace a model-cost event to its ``task_id`` (R33.5).

        Raises :class:`LookupError` if the event does not exist and
        :class:`ValueError` if it is not a Cost_Ledger event.
        """
        event = self._events.get(cost_event_id)
        if event is None:
            raise LookupError(f"cost event not found: {cost_event_id!r}")
        if event.event_type not in LEDGER_EVENT_TYPES[LedgerType.COST]:
            raise ValueError(
                f"event {cost_event_id!r} is not a cost event "
                f"(event_type={event.event_type.value})"
            )
        return event.task_id

    def trace_state_change_to_actor(self, event_id: str) -> StateProvenance:
        """Trace any state-change event to its ``actor_id`` + ``causation_id``.

        Raises :class:`LookupError` if the event does not exist (R33.5 / R19.9).
        """
        event = self._events.get(event_id)
        if event is None:
            raise LookupError(f"event not found: {event_id!r}")
        return StateProvenance(
            actor_id=event.actor_id, causation_id=event.causation_id
        )

    # -- internals -----------------------------------------------------------
    def _result_hashes_for_claim(self, claim_id: str) -> set[str]:
        hashes: set[str] = set()
        for payload in self._iter_payloads():
            if not self._payload_mentions_claim(payload, claim_id):
                continue
            self._collect_hashes(payload, hashes)
        return hashes

    def _artifacts_for_result_hashes(self, result_hashes: set[str]) -> list[str]:
        artifacts: set[str] = set()
        for payload in self._iter_payloads():
            payload_hash = payload.get("result_hash")
            payload_hashes = payload.get("result_hashes")
            mentioned = set()
            if isinstance(payload_hash, str):
                mentioned.add(payload_hash)
            if isinstance(payload_hashes, list):
                mentioned.update(h for h in payload_hashes if isinstance(h, str))
            if not (mentioned & result_hashes):
                continue
            artifact_id = payload.get("artifact_id")
            artifact_ids = payload.get("artifact_ids")
            if isinstance(artifact_id, str):
                artifacts.add(artifact_id)
            if isinstance(artifact_ids, list):
                artifacts.update(a for a in artifact_ids if isinstance(a, str))
        return sorted(artifacts)

    def _iter_payloads(self):
        for row in self._conn.execute("SELECT payload_json FROM events"):
            yield json.loads(row["payload_json"])

    @staticmethod
    def _payload_mentions_claim(payload: dict, claim_id: str) -> bool:
        if payload.get("claim_id") == claim_id:
            return True
        claim_ids = payload.get("claim_ids")
        return isinstance(claim_ids, list) and claim_id in claim_ids

    @staticmethod
    def _collect_hashes(payload: dict, into: set[str]) -> None:
        single = payload.get("result_hash")
        if isinstance(single, str):
            into.add(single)
        many = payload.get("result_hashes")
        if isinstance(many, list):
            into.update(h for h in many if isinstance(h, str))

    def _row_to_entry(
        self, ledger_type: LedgerType, row: sqlite3.Row
    ) -> LedgerEntry:
        return LedgerEntry(
            ledger_type=ledger_type,
            event_id=row["event_id"],
            event_type=EventType(row["event_type"]),
            project_id=row["project_id"],
            task_id=row["task_id"],
            payload=json.loads(row["payload_json"]),
            created_at=_text_to_dt(row["created_at"]),
            actor_id=row["actor_id"],
            constitution_version=row["constitution_version"],
            correlation_id=row["correlation_id"],
            causation_id=row["causation_id"],
        )


__all__ = [
    "LedgerType",
    "LedgerEntry",
    "StateProvenance",
    "LedgerProjection",
    "LEDGER_EVENT_TYPES",
]
