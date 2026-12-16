"""Unit tests for the deterministic Permission Gate (spec task 7.1, Req 31).

Covers, against a real on-disk SQLite database where the gate emits events:

* ``classify_permission_level`` maps each action kind to its P0-P4 level, with
  the fail-safe P3 default for UNKNOWN (R31.2-R31.6/R31.10-R31.14);
* the unconditional escalation set forces FORCE_ESCALATION regardless of AI
  proposal (R31.7) and cannot be discounted;
* P2 actions create a Budget_Reservation via CostSentinel and escalate when the
  budget is insufficient (R31.4 + Req 27);
* every decision maps to exactly one four-valued Control_Plane_Verdict (R4.7),
  REQUEST_EVIDENCE never being produced here;
* sensitive operations get an independent check and are never discounted by an
  evidence origin (R32.5);
* a failed precondition yields REJECT_EXECUTION (R4.9);
* every verdict is recorded as a PERMISSION_DECIDED event (R31.9).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import (
    ActorRef,
    ControlPlaneVerdict,
    EventType,
    PermissionLevel,
    SideEffectClass,
    SideEffectLevel,
    Task,
    TaskState,
)
from dual_ai_orchestrator.control_plane import (
    Action,
    ActionKind,
    CostSentinel,
    P0_ACTIONS,
    P1_ACTIONS,
    P2_ACTIONS,
    P3_ACTIONS,
    P4_ACTIONS,
    PermissionGate,
    SensitiveOperation,
    UNCONDITIONAL_ESCALATION_SET,
    classify_permission_level,
    to_control_plane_verdict,
)
from dual_ai_orchestrator.persistence import EventStore, init_db

_CLOCK = lambda: datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def store(db: sqlite3.Connection) -> EventStore:
    return EventStore(db)


def _sentinel(db: sqlite3.Connection, store: EventStore, *, hard_budget: float) -> CostSentinel:
    return CostSentinel(
        db,
        store,
        project_id="p1",
        hard_budget=hard_budget,
        constitution_version=1,
        clock=_CLOCK,
    )


def _gate(store: EventStore, cost_sentinel: CostSentinel | None = None) -> PermissionGate:
    return PermissionGate(store, cost_sentinel=cost_sentinel, clock=_CLOCK)


def _count_permission_events(db: sqlite3.Connection) -> int:
    return db.execute(
        "SELECT COUNT(*) AS n FROM events WHERE event_type = ?",
        (EventType.PERMISSION_DECIDED.value,),
    ).fetchone()["n"]


def _task(task_id: str = "t1") -> Task:
    return Task(
        task_id=task_id,
        attempt_id="a1",
        idempotency_key=f"idem-{task_id}",
        side_effect_level=SideEffectLevel.REVERSIBLE_WRITE,
        side_effect_class=SideEffectClass.IDEMPOTENT_EXTERNAL,
        state=TaskState.RUNNING,
    )


def _action(kind: ActionKind, **kw) -> Action:
    base = dict(action_id="act-1", project_id="p1", kind=kind, task_id="t1")
    base.update(kw)
    return Action(**base)


# --- classify_permission_level: P0-P4 rule table ----------------------------
@pytest.mark.parametrize("kind", sorted(P0_ACTIONS, key=lambda k: k.value))
def test_classify_p0(kind: ActionKind) -> None:
    assert classify_permission_level(_action(kind)) is PermissionLevel.P0


@pytest.mark.parametrize("kind", sorted(P1_ACTIONS, key=lambda k: k.value))
def test_classify_p1(kind: ActionKind) -> None:
    assert classify_permission_level(_action(kind)) is PermissionLevel.P1


@pytest.mark.parametrize("kind", sorted(P2_ACTIONS, key=lambda k: k.value))
def test_classify_p2(kind: ActionKind) -> None:
    assert classify_permission_level(_action(kind)) is PermissionLevel.P2


@pytest.mark.parametrize("kind", sorted(P3_ACTIONS, key=lambda k: k.value))
def test_classify_p3(kind: ActionKind) -> None:
    assert classify_permission_level(_action(kind)) is PermissionLevel.P3


@pytest.mark.parametrize("kind", sorted(P4_ACTIONS, key=lambda k: k.value))
def test_classify_p4(kind: ActionKind) -> None:
    assert classify_permission_level(_action(kind)) is PermissionLevel.P4


def test_classify_unknown_failsafe_p3() -> None:
    # R31.13: cannot deterministically deem <= P2 -> fail-safe P3.
    assert classify_permission_level(_action(ActionKind.UNKNOWN)) is PermissionLevel.P3


def test_rule_sets_are_disjoint_and_cover_all_kinds() -> None:
    sets = [P0_ACTIONS, P1_ACTIONS, P2_ACTIONS, P3_ACTIONS, P4_ACTIONS]
    # pairwise disjoint
    seen: set[ActionKind] = set()
    for s in sets:
        assert not (seen & s)
        seen |= s
    # every kind except UNKNOWN belongs to exactly one set
    classified = set().union(*sets)
    all_kinds = set(ActionKind) - {ActionKind.UNKNOWN}
    assert classified == all_kinds


def test_unconditional_set_equals_p4() -> None:
    # Layer 0 and layer 1 are mutually consistent (R31.6/R31.7).
    assert UNCONDITIONAL_ESCALATION_SET == P4_ACTIONS


# --- the four-valued mapping (R4.7) -----------------------------------------
def test_decision_to_control_plane_verdict_mapping() -> None:
    assert to_control_plane_verdict("ALLOW") is ControlPlaneVerdict.ALLOW_EXECUTION
    assert to_control_plane_verdict("ALLOW_AND_LEDGER") is ControlPlaneVerdict.ALLOW_EXECUTION
    assert (
        to_control_plane_verdict("ALLOW_WITH_RESERVATION")
        is ControlPlaneVerdict.ALLOW_EXECUTION
    )
    assert to_control_plane_verdict("ESCALATE_HUMAN") is ControlPlaneVerdict.FORCE_ESCALATION
    assert to_control_plane_verdict("REJECT") is ControlPlaneVerdict.REJECT_EXECUTION


# --- gate: P0 / P1 auto-allow -----------------------------------------------
def test_gate_p0_allows(db, store) -> None:
    gate = _gate(store)
    outcome = gate.gate(_action(ActionKind.READ_LEDGER))
    assert outcome.verdict.decision == "ALLOW_AND_LEDGER"
    assert outcome.control_plane_verdict is ControlPlaneVerdict.ALLOW_EXECUTION
    assert outcome.allowed
    assert outcome.reservation_id is None


def test_gate_p1_allows(db, store) -> None:
    gate = _gate(store)
    outcome = gate.gate(_action(ActionKind.EDIT_LOCAL_FILE))
    assert outcome.verdict.level is PermissionLevel.P1
    assert outcome.control_plane_verdict is ControlPlaneVerdict.ALLOW_EXECUTION


# --- gate: P3 / P4 forced escalation ----------------------------------------
def test_gate_p3_escalates(db, store) -> None:
    gate = _gate(store)
    outcome = gate.gate(_action(ActionKind.CHANGE_PAPER_MAINLINE))
    assert outcome.verdict.decision == "ESCALATE_HUMAN"
    assert outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION
    assert not outcome.allowed


def test_gate_unconditional_escalation_not_overridable(db, store) -> None:
    # R31.7/R31.8: even with an AI proposer asserting otherwise, escalate.
    gate = _gate(store)
    action = _action(
        ActionKind.PAPER_SUBMISSION,
        proposed_by=ActorRef(actor_type="executor", actor_id="exec-1"),
    )
    outcome = gate.gate(action)
    assert outcome.verdict.level is PermissionLevel.P4
    assert outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION


def test_gate_irreversible_delete_is_p4(db, store) -> None:
    # R31.14: deleting result files / raw data is irreversible -> P4 unconditional.
    gate = _gate(store)
    outcome = gate.gate(_action(ActionKind.IRREVERSIBLE_DELETE))
    assert outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION


def test_remove_baseline_reversible_is_p3_delete_data_is_p4() -> None:
    # R31.14 boundary: removing a baseline (reversible) P3 vs deleting its data P4.
    assert (
        classify_permission_level(_action(ActionKind.REMOVE_OR_DISABLE_BASELINE))
        is PermissionLevel.P3
    )
    assert (
        classify_permission_level(_action(ActionKind.IRREVERSIBLE_DELETE))
        is PermissionLevel.P4
    )


# --- gate: P2 budget reservation (Req 27 integration) -----------------------
def test_gate_p2_reserves_within_budget(db, store) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    gate = _gate(store, cs)
    action = _action(ActionKind.CALL_MODEL, estimated_upper_bound=30.0, provider="openai", model="gpt-x")
    outcome = gate.gate(action, task=_task())

    assert outcome.verdict.decision == "ALLOW_WITH_RESERVATION"
    assert outcome.control_plane_verdict is ControlPlaneVerdict.ALLOW_EXECUTION
    assert outcome.reservation_id is not None
    res = cs.get(outcome.reservation_id)
    assert res is not None and res.status == "reserved" and res.estimated_upper_bound == 30.0


def test_gate_p2_escalates_when_budget_insufficient(db, store) -> None:
    cs = _sentinel(db, store, hard_budget=20.0)
    gate = _gate(store, cs)
    action = _action(ActionKind.CALL_MODEL, estimated_upper_bound=30.0, provider="openai", model="gpt-x")
    outcome = gate.gate(action, task=_task())

    assert outcome.verdict.decision == "ESCALATE_HUMAN"
    assert outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION
    assert outcome.reservation_id is None
    # nothing reserved
    assert cs.totals().used == 0.0


def test_gate_p2_without_sentinel_raises(db, store) -> None:
    gate = _gate(store)  # no cost sentinel
    with pytest.raises(RuntimeError):
        gate.gate(_action(ActionKind.CALL_MODEL, estimated_upper_bound=1.0), task=_task())


def test_gate_p2_without_task_raises(db, store) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    gate = _gate(store, cs)
    with pytest.raises(ValueError):
        gate.gate(_action(ActionKind.CALL_MODEL, estimated_upper_bound=1.0))


# --- R32.5: sensitive operations get an independent, non-discounted check ----
def test_network_request_floors_a_read_to_p2(db, store) -> None:
    # An otherwise-P0 read that issues a network request is floored to P2 (R32.5).
    action = _action(
        ActionKind.READ_ARTIFACT,
        sensitive_operations=frozenset({SensitiveOperation.NETWORK_REQUEST}),
    )
    assert classify_permission_level(action) is PermissionLevel.P2


def test_system_command_from_evidence_floors_to_p3(db, store) -> None:
    # R32.5 + Req 32: evidence-sourced system command is NOT auto-allowed.
    gate = _gate(store)
    action = _action(
        ActionKind.EDIT_LOCAL_FILE,  # nominally P1
        sensitive_operations=frozenset({SensitiveOperation.SYSTEM_COMMAND}),
        from_untrusted_evidence=True,
    )
    assert classify_permission_level(action) is PermissionLevel.P3
    outcome = gate.gate(action)
    assert outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION


def test_evidence_origin_never_lowers_level() -> None:
    # Req 32 core invariant: origin can only raise, never lower.
    plain = _action(ActionKind.READ_LEDGER)
    from_evidence = _action(ActionKind.READ_LEDGER, from_untrusted_evidence=True)
    assert classify_permission_level(plain) == classify_permission_level(from_evidence)


# --- R4.9: failed precondition -> REJECT ------------------------------------
def test_failed_precondition_rejects(db, store) -> None:
    gate = _gate(store)
    outcome = gate.gate(_action(ActionKind.READ_LEDGER, precondition_met=False))
    assert outcome.verdict.decision == "REJECT"
    assert outcome.control_plane_verdict is ControlPlaneVerdict.REJECT_EXECUTION
    assert not outcome.allowed


# --- R31.9: every verdict is recorded as a PERMISSION_DECIDED event ----------
def test_gate_records_permission_decided_event(db, store) -> None:
    gate = _gate(store)
    outcome = gate.gate(_action(ActionKind.CHANGE_PAPER_MAINLINE))
    assert outcome.event.event_type is EventType.PERMISSION_DECIDED
    assert outcome.event.actor_type == "control_plane"
    assert outcome.event.actor_id == "permission_gate"
    assert outcome.event.payload_json["decision"] == "ESCALATE_HUMAN"
    assert outcome.event.payload_json["control_plane_verdict"] == "FORCE_ESCALATION"

    assert _count_permission_events(db) == 1


def test_every_kind_produces_exactly_one_verdict_and_one_event(db, store) -> None:
    # R31.1: exactly one verdict per action; one PERMISSION_DECIDED per gate call.
    cs = _sentinel(db, store, hard_budget=10_000.0)
    gate = _gate(store, cs)
    n = 0
    for kind in ActionKind:
        action = _action(kind, action_id=f"act-{kind.value}", estimated_upper_bound=1.0)
        outcome = gate.gate(action, task=_task())
        n += 1
        # verdict decision maps to one of the three gate-produced verdicts
        assert outcome.control_plane_verdict in (
            ControlPlaneVerdict.ALLOW_EXECUTION,
            ControlPlaneVerdict.FORCE_ESCALATION,
            ControlPlaneVerdict.REJECT_EXECUTION,
        )
        # never REQUEST_EVIDENCE (that is Supervisor Triage, not the gate)
        assert outcome.control_plane_verdict is not ControlPlaneVerdict.REQUEST_EVIDENCE
    assert _count_permission_events(db) == n
