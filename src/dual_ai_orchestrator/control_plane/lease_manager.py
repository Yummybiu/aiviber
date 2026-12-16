"""Lease + fencing-token manager (spec task 5.1, Req 28).

The :class:`LeaseManager` is the deterministic, **non-AI** control-plane core
that hands out task execution leases and the monotonically-increasing fencing
tokens that gate result/state submission. It is the load-bearing defence
against *zombie workers* - a worker that stalled, lost its lease, then woke up
and tried to commit a stale result must never be able to pollute state.

Design mapping (design.md "子系统 4：Lease 与 Fencing Token" + the
``LeaseManager`` code sketch):

* :meth:`acquire` (R28.1 / R28.6) - allocate a :class:`Lease`
  (``lease_id`` / ``lease_expire_at`` / ``worker_id`` / ``fencing_token``) whose
  token is **strictly greater than every token this task has ever been issued**
  (computed as ``MAX(fencing_token) + 1`` over the task's full lease history).
  Emits ``LEASE_ACQUIRED``. The ``ux_one_active_lease`` partial unique index
  guarantees the core invariant (R28.2): at most one *active* lease per task.
* :meth:`is_valid_token` (R28.3) - is the supplied token the task's current
  latest token, held by a still-active, non-expired lease?
* :meth:`commit_with_token` (R28.4) - accept a commit only from the latest
  token; a non-latest (stale / superseded) token is **rejected**, recorded as a
  "stale result pending adjudication" (carried in a ``LEASE_EXPIRED`` event,
  which projects into the Incident_Ledger), and never applied as valid state.
* :meth:`expire_if_stale` (R28.5) - once ``lease_expire_at`` has passed without
  renewal, deactivate the lease (``active = 0``) so a new, higher-token lease
  can be issued. Emits ``LEASE_EXPIRED``.

Persistence is **reused, not rebuilt**: this module writes only to the existing
``leases`` table (with its ``ux_one_active_lease`` / ``ix_lease_token`` indexes)
and appends every lease event through the existing
:class:`~dual_ai_orchestrator.persistence.event_store.EventStore`. Because
``EventStore.append`` commits the connection, the table mutation and its event
are committed together; if the event write fails the whole transaction rolls
back, so no lease state survives without its event (R33.7 consistency).

Monotonicity is implemented by querying ``MAX(fencing_token) + 1`` over *all*
leases for the task (active or not), so a token is strictly greater than every
historical token even across expiries and re-issues.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from dual_ai_orchestrator.common.models import Event, EventType, Lease
from dual_ai_orchestrator.persistence.event_store import EventStore

__all__ = [
    "DEFAULT_LEASE_TTL_SECONDS",
    "CommitOutcome",
    "LeaseHeldError",
    "LeaseManager",
]

#: Default time-to-live for a freshly acquired lease, in seconds. Overridable
#: per :meth:`LeaseManager.acquire` call (``ttl_seconds`` / ``expire_at``).
DEFAULT_LEASE_TTL_SECONDS: float = 120.0

#: Injectable UTC-aware "now" provider (mirrors the RuntimeGovernor convention).
Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    """Default clock: timezone-aware UTC now (injectable for tests)."""
    return datetime.now(timezone.utc)


def _dt_to_text(dt: datetime) -> str:
    """Serialize a datetime to ISO-8601 text with millisecond precision."""
    return dt.isoformat(timespec="milliseconds")


def _text_to_dt(text: str) -> datetime:
    """Parse ISO-8601 text back to a datetime (tz-aware where present)."""
    return datetime.fromisoformat(text)


def _as_aware(dt: datetime) -> datetime:
    """Normalise a datetime to UTC-aware so comparisons never mix naive/aware."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _serialize_result(result: Any) -> Any:
    """Best-effort JSON-friendly view of a worker result for event payloads."""
    if result is None or isinstance(result, (str, int, float, bool, dict, list)):
        return result
    model_dump = getattr(result, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="json")
        except TypeError:  # pragma: no cover - non-pydantic model_dump signature
            return model_dump()
    return str(result)


class LeaseHeldError(RuntimeError):
    """Raised by :meth:`LeaseManager.acquire` when a *valid* active lease exists.

    The core invariant (R28.2) allows at most one active lease per task; a new
    lease can only be issued once the incumbent is expired (see
    :meth:`LeaseManager.expire_if_stale`).
    """

    def __init__(self, task_id: str, fencing_token: int) -> None:
        self.task_id = task_id
        self.fencing_token = fencing_token
        super().__init__(
            f"task {task_id!r} already holds a valid active lease "
            f"(fencing_token={fencing_token}); expire it before re-acquiring"
        )


@dataclass(frozen=True, slots=True)
class CommitOutcome:
    """Result of :meth:`LeaseManager.commit_with_token` (R28.4).

    ``accepted`` is ``True`` only when the submitter holds the task's current
    latest fencing token (held by a live lease). When ``False`` the commit was
    rejected as a stale/zombie submission: it is *not* applied as valid state,
    is recorded for adjudication (``lease_expired_event_id``), and the task's
    current latest token (if any) is reported in ``current_token``.
    """

    task_id: str
    fencing_token: int
    accepted: bool
    current_token: int | None
    reason: str
    recorded_stale: bool = False
    lease_expired_event_id: str | None = None


class LeaseManager:
    """Deterministic lease + fencing-token authority over the ``leases`` table.

    Parameters
    ----------
    conn:
        The shared :class:`sqlite3.Connection` (schema already applied). The
        caller owns its lifecycle.
    event_store:
        Existing :class:`EventStore` used to append ``LEASE_ACQUIRED`` /
        ``LEASE_EXPIRED`` events (the only writable state sink, Req 33).
    project_id:
        Project the leased tasks belong to (carried on every emitted event).
    constitution_version:
        Active constitution version bound to emitted events (R29.2); must be
        ``>= 1`` to satisfy :class:`Event`.
    clock:
        Injectable UTC-aware "now" provider (defaults to :func:`_utcnow`).
    default_lease_ttl_seconds:
        TTL applied when :meth:`acquire` is not given an explicit expiry.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        event_store: EventStore,
        *,
        project_id: str,
        constitution_version: int = 1,
        clock: Clock | None = None,
        default_lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    ) -> None:
        if constitution_version < 1:
            raise ValueError("constitution_version must be >= 1")
        if default_lease_ttl_seconds <= 0:
            raise ValueError("default_lease_ttl_seconds must be positive")
        self._conn = conn
        self._events = event_store
        self._project_id = project_id
        self._constitution_version = constitution_version
        self._clock: Clock = clock or _utcnow
        self._default_ttl = float(default_lease_ttl_seconds)

    # -- acquire (R28.1 / R28.6) ---------------------------------------------
    def acquire(
        self,
        task_id: str,
        worker_id: str,
        *,
        expire_at: datetime | None = None,
        ttl_seconds: float | None = None,
        now: datetime | None = None,
    ) -> Lease:
        """Allocate a lease + a strictly-greater fencing token for ``task_id``.

        If an active lease already exists it must first be released by expiry:
        a *stale* incumbent is expired automatically (emitting ``LEASE_EXPIRED``)
        and a *still-valid* incumbent causes :class:`LeaseHeldError` (preserving
        the at-most-one-active-lease invariant, R28.2). The new token is
        ``MAX(fencing_token) + 1`` over the task's whole history, so it is
        strictly greater than every token ever issued for the task (R28.6).
        Emits ``LEASE_ACQUIRED`` (R28.1).
        """
        at = _as_aware(now or self._clock())

        incumbent = self._active_lease(task_id)
        if incumbent is not None:
            if self._is_stale(incumbent, at):
                self.expire_if_stale(task_id, now=at)
            else:
                raise LeaseHeldError(task_id, incumbent.fencing_token)

        next_token = self._max_token(task_id) + 1
        if expire_at is not None:
            lease_expire_at = _as_aware(expire_at)
        else:
            ttl = self._default_ttl if ttl_seconds is None else float(ttl_seconds)
            lease_expire_at = at + timedelta(seconds=ttl)

        lease = Lease(
            lease_id=uuid.uuid4().hex,
            task_id=task_id,
            worker_id=worker_id,
            lease_expire_at=lease_expire_at,
            fencing_token=next_token,
        )

        # Mutation first, then the event: EventStore.append commits both. If the
        # event write fails it rolls back the insert, so no lease survives
        # without its LEASE_ACQUIRED record (R33.7).
        self._conn.execute(
            "INSERT INTO leases ("
            "lease_id, task_id, worker_id, lease_expire_at, fencing_token, active, created_at"
            ") VALUES (?, ?, ?, ?, ?, 1, ?)",
            (
                lease.lease_id,
                lease.task_id,
                lease.worker_id,
                _dt_to_text(lease_expire_at),
                lease.fencing_token,
                _dt_to_text(at),
            ),
        )
        self._events.append(
            self._make_event(
                task_id=task_id,
                event_type=EventType.LEASE_ACQUIRED,
                created_at=at,
                payload={
                    "lease_id": lease.lease_id,
                    "worker_id": worker_id,
                    "fencing_token": lease.fencing_token,
                    "lease_expire_at": _dt_to_text(lease_expire_at),
                },
            )
        )
        return lease

    # -- token validity (R28.3) ----------------------------------------------
    def is_valid_token(
        self, task_id: str, fencing_token: int, *, now: datetime | None = None
    ) -> bool:
        """Is ``fencing_token`` the task's current latest, live token (R28.3)?

        Returns ``True`` only when there is an active, non-expired lease for the
        task whose ``fencing_token`` equals the supplied one. A superseded token,
        or one whose lease has expired, is not valid. This is a pure read - it
        never mutates lease state.
        """
        at = _as_aware(now or self._clock())
        active = self._active_lease(task_id)
        if active is None:
            return False
        if self._is_stale(active, at):
            return False
        return active.fencing_token == fencing_token

    # -- commit gating (R28.4) -----------------------------------------------
    def commit_with_token(
        self,
        task_id: str,
        fencing_token: int,
        result: Any,
        *,
        now: datetime | None = None,
    ) -> CommitOutcome:
        """Gate a result/state submission on the fencing token (R28.4).

        Accepts the commit iff the token is the task's current latest live token.
        A stale/superseded token is rejected, *not* applied as valid state, and
        recorded as a "stale result pending adjudication" via a ``LEASE_EXPIRED``
        event (Incident_Ledger projection) so a Human or deterministic rule can
        later adjudicate it.
        """
        at = _as_aware(now or self._clock())
        if self.is_valid_token(task_id, fencing_token, now=at):
            return CommitOutcome(
                task_id=task_id,
                fencing_token=fencing_token,
                accepted=True,
                current_token=fencing_token,
                reason="latest fencing_token; commit accepted",
            )

        current_token = self._latest_active_token(task_id, at)
        event = self._make_event(
            task_id=task_id,
            event_type=EventType.LEASE_EXPIRED,
            created_at=at,
            payload={
                "rejected": True,
                "reason": "stale_fencing_token",
                "submitted_fencing_token": fencing_token,
                "current_fencing_token": current_token,
                "stale_result": _serialize_result(result),
            },
        )
        self._events.append(event)
        return CommitOutcome(
            task_id=task_id,
            fencing_token=fencing_token,
            accepted=False,
            current_token=current_token,
            reason=(
                f"stale fencing_token {fencing_token}; current is {current_token}; "
                "recorded as stale result pending adjudication"
            ),
            recorded_stale=True,
            lease_expired_event_id=event.event_id,
        )

    # -- expiry (R28.5) -------------------------------------------------------
    def expire_if_stale(self, task_id: str, *, now: datetime | None = None) -> bool:
        """Expire the task's active lease if past ``lease_expire_at`` (R28.5).

        Returns ``True`` when an active lease was found stale and deactivated
        (freeing the ``ux_one_active_lease`` slot so a higher-token lease can be
        issued), emitting ``LEASE_EXPIRED``. Returns ``False`` when there is no
        active lease or it has not yet expired.
        """
        at = _as_aware(now or self._clock())
        active = self._active_lease(task_id)
        if active is None or not self._is_stale(active, at):
            return False

        self._conn.execute(
            "UPDATE leases SET active = 0 WHERE task_id = ? AND fencing_token = ? AND active = 1",
            (task_id, active.fencing_token),
        )
        self._events.append(
            self._make_event(
                task_id=task_id,
                event_type=EventType.LEASE_EXPIRED,
                created_at=at,
                payload={
                    "rejected": False,
                    "reason": "lease_expired_stale",
                    "lease_id": active.lease_id,
                    "worker_id": active.worker_id,
                    "fencing_token": active.fencing_token,
                    "lease_expire_at": _dt_to_text(_as_aware(active.lease_expire_at)),
                },
            )
        )
        return True

    # -- internals -----------------------------------------------------------
    def _active_lease(self, task_id: str) -> Lease | None:
        """The task's single active lease (``active = 1``), or ``None``."""
        row = self._conn.execute(
            "SELECT lease_id, task_id, worker_id, lease_expire_at, fencing_token "
            "FROM leases WHERE task_id = ? AND active = 1",
            (task_id,),
        ).fetchone()
        return self._row_to_lease(row) if row is not None else None

    def _max_token(self, task_id: str) -> int:
        """Highest fencing token ever issued for the task (0 if none)."""
        row = self._conn.execute(
            "SELECT MAX(fencing_token) AS m FROM leases WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        return 0 if row is None or row["m"] is None else int(row["m"])

    def _latest_active_token(self, task_id: str, now: datetime) -> int | None:
        """The current latest *live* token, or ``None`` if no valid lease."""
        active = self._active_lease(task_id)
        if active is None or self._is_stale(active, now):
            return None
        return active.fencing_token

    @staticmethod
    def _is_stale(lease: Lease, now: datetime) -> bool:
        """A lease is stale once ``now`` has reached its expiry (R28.5)."""
        return now >= _as_aware(lease.lease_expire_at)

    @staticmethod
    def _row_to_lease(row: sqlite3.Row) -> Lease:
        return Lease(
            lease_id=row["lease_id"],
            task_id=row["task_id"],
            worker_id=row["worker_id"],
            lease_expire_at=_text_to_dt(row["lease_expire_at"]),
            fencing_token=int(row["fencing_token"]),
        )

    def _make_event(
        self,
        *,
        task_id: str,
        event_type: EventType,
        created_at: datetime,
        payload: dict,
    ) -> Event:
        return Event(
            event_id=uuid.uuid4().hex,
            project_id=self._project_id,
            task_id=task_id,
            event_type=event_type,
            payload_json=payload,
            created_at=created_at,
            actor_type="control_plane",
            actor_id="lease_manager",
            constitution_version=self._constitution_version,
            correlation_id=task_id,
            causation_id=None,
        )
