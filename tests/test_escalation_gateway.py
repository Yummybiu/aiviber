"""Unit tests for the Escalation Gateway Incident_Package builder (spec task 8.1).

Covers, against a real on-disk SQLite database:

* :func:`build_incident_package` populates every R16.1 fixed field, surfaces
  ``irreversible_occurred`` (R16.6) and ``provider_side_uncertainty`` (R26.9)
  verbatim, and offers the four one-click options for the selected set
  (R16.2 default / R25.4 MVP);
* :meth:`EscalationGateway.create_incident` appends one ``INCIDENT_CREATED``
  event that projects into the read-only ``incident_ledger`` (R16.5 / Req 33);
* the task 8.3 de-duplication boundary methods are declared but not yet
  implemented.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import CheckpointRef, EventType, IncidentPackage
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    DEFAULT_INCIDENT_OPTIONS,
    MVP_INCIDENT_OPTIONS,
    EscalationContext,
    EscalationGateway,
    IncidentOptionSet,
    build_incident_package,
)
from dual_ai_orchestrator.persistence import (
    EventStore,
    LedgerProjection,
    LedgerType,
    init_db,
)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def gateway(db: sqlite3.Connection) -> EscalationGateway:
    return EscalationGateway(EventStore(db))


def _ckpt() -> CheckpointRef:
    return CheckpointRef(checkpoint_id="ckpt-1", session_id="s1", cycle_seq=7)


def _ctx(**overrides) -> EscalationContext:
    base = dict(
        project_id="p1",
        task_id="t1",
        failure_category="balance_exhausted",
        what_happened="API balance ran out mid-cycle",
        what_completed="cycles 0-6 persisted",
        irreversible_occurred=False,
        system_status="PAUSED_NEEDS_HUMAN",
        suggested_human_action="top up balance then resume",
        safe_resume_point=_ckpt(),
    )
    base.update(overrides)
    return EscalationContext(**base)


# --- build_incident_package: fixed fields (R16.1) ---------------------------
def test_package_carries_all_fixed_fields() -> None:
    ctx = _ctx()
    pkg = build_incident_package(ctx, incident_id="inc-1")

    assert pkg.incident_id == "inc-1"
    assert pkg.project == "p1"
    assert pkg.current_task == "t1"
    assert pkg.failure_category == "balance_exhausted"
    assert pkg.what_happened == "API balance ran out mid-cycle"
    assert pkg.what_completed == "cycles 0-6 persisted"
    assert pkg.system_status == "PAUSED_NEEDS_HUMAN"
    assert pkg.suggested_human_action == "top up balance then resume"
    assert pkg.safe_resume_point == _ckpt()


def test_incident_id_is_allocated_when_absent() -> None:
    pkg = build_incident_package(_ctx())
    assert pkg.incident_id  # non-empty allocated id


# --- irreversible / provider-side flags (R16.6 / R26.9) ---------------------
@pytest.mark.parametrize("flag", [True, False])
def test_irreversible_occurred_is_recorded_verbatim(flag: bool) -> None:
    pkg = build_incident_package(_ctx(irreversible_occurred=flag))
    assert pkg.irreversible_occurred is flag


@pytest.mark.parametrize("flag", [True, False])
def test_provider_side_uncertainty_is_recorded_verbatim(flag: bool) -> None:
    pkg = build_incident_package(_ctx(provider_side_uncertainty=flag))
    assert pkg.provider_side_uncertainty is flag


def test_provider_side_uncertainty_defaults_false() -> None:
    assert build_incident_package(_ctx()).provider_side_uncertainty is False


# --- one-click options (R16.2 default / R25.4 MVP) --------------------------
def test_default_option_set() -> None:
    pkg = build_incident_package(_ctx(option_set=IncidentOptionSet.DEFAULT))
    assert pkg.options == list(DEFAULT_INCIDENT_OPTIONS)
    assert pkg.options == ["Resume", "Use backup model", "Pause", "Open logs"]


def test_mvp_option_set() -> None:
    pkg = build_incident_package(_ctx(option_set=IncidentOptionSet.MVP))
    assert pkg.options == list(MVP_INCIDENT_OPTIONS)
    assert pkg.options == ["RESUME", "USE_BACKUP_MODEL", "PAUSE", "ABORT_TASK"]


def test_options_are_exactly_four() -> None:
    for option_set in IncidentOptionSet:
        pkg = build_incident_package(_ctx(option_set=option_set))
        assert len(pkg.options) == 4


def test_default_is_the_default_option_set() -> None:
    assert build_incident_package(_ctx()).options == list(DEFAULT_INCIDENT_OPTIONS)


# --- create_incident: records INCIDENT_CREATED + projects to ledger ---------
def test_create_incident_appends_one_incident_created_event(
    gateway: EscalationGateway, db: sqlite3.Connection
) -> None:
    ctx = _ctx(option_set=IncidentOptionSet.MVP)
    created_at = datetime(2024, 5, 1, 9, 0, 0, 250000, tzinfo=timezone.utc)

    pkg, event = gateway.create_incident(
        ctx, incident_id="inc-9", event_id="ev-1", created_at=created_at
    )

    assert isinstance(pkg, IncidentPackage)
    assert event.event_type == EventType.INCIDENT_CREATED
    assert event.event_id == "ev-1"
    assert event.project_id == "p1"
    assert event.task_id == "t1"
    assert event.actor_type == "control_plane"
    assert event.created_at == created_at

    # Persisted and retrievable.
    fetched = EventStore(db).get("ev-1")
    assert fetched is not None
    assert fetched.payload_json["incident_id"] == "inc-9"
    assert fetched.payload_json["option_set"] == "mvp"
    assert fetched.payload_json["incident_package"]["options"] == list(
        MVP_INCIDENT_OPTIONS
    )


def test_incident_event_projects_into_incident_ledger(
    gateway: EscalationGateway, db: sqlite3.Connection
) -> None:
    ctx = _ctx(irreversible_occurred=True, provider_side_uncertainty=True)
    pkg, _ = gateway.create_incident(ctx, incident_id="inc-led", event_id="ev-led")

    ledger = LedgerProjection(db)
    entries = ledger.project(LedgerType.INCIDENT, project_id="p1")

    assert len(entries) == 1
    entry = entries[0]
    assert entry.event_type == EventType.INCIDENT_CREATED
    assert entry.payload["incident_id"] == "inc-led"
    package = entry.payload["incident_package"]
    assert package["irreversible_occurred"] is True
    assert package["provider_side_uncertainty"] is True
    # Ledger row is traceable back to its source Event (R19.8).
    assert ledger.source_event(entry) is not None


def test_correlation_id_falls_back_to_derived_value(
    gateway: EscalationGateway,
) -> None:
    _, event = gateway.create_incident(_ctx(correlation_id=None))
    assert event.correlation_id == "escalation:p1:t1"


def test_explicit_correlation_id_is_preserved(gateway: EscalationGateway) -> None:
    _, event = gateway.create_incident(_ctx(correlation_id="corr-xyz"))
    assert event.correlation_id == "corr-xyz"


# --- task 8.3 boundary: now implemented (see test_escalation_dedup.py) ------
def test_dedup_methods_are_implemented(gateway: EscalationGateway) -> None:
    """derive_escalation_key / escalate_deduplicated are implemented in task 8.3.

    They now require the four-segment-key inputs (escalation_category +
    cause_signature); without them they raise ``ValueError`` (not
    ``NotImplementedError``). Full dedup behaviour is covered in
    ``test_escalation_dedup.py``.
    """
    ctx = _ctx()  # no escalation_category / cause_signature
    with pytest.raises(ValueError):
        gateway.derive_escalation_key(ctx)
    with pytest.raises(ValueError):
        gateway.escalate_deduplicated(ctx)
