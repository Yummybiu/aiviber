"""Unit tests for the two-layer Triage resolution (spec task 15.1, Req 7/8).

Covers:

* the deterministic hard guardrail (PermissionGate FORCE_ESCALATION) forces
  ESCALATE_HUMAN and **cannot be overridden** by any AI Supervisor suggestion
  (R8.1/8.2/8.3/8.5, R31.5/31.6/31.7, R31.8);
* the R8.6 (two consecutive non-converging rounds) and R8.7 (ambiguous external
  side-effect outcome) deterministic escalation triggers;
* layer-2 adoption of the Supervisor suggestion when no guardrail fires
  (R7.2/7.3/7.4);
* the result is always exactly one of the three mutually exclusive / exhaustive
  Triage classes (R7.2);
* the convenience wrapper that reuses the real PermissionGate (spec task 7.1).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.cognitive_plane import (
    TriageContext,
    TriageResolution,
    resolve_triage,
    resolve_triage_for_action,
)
from dual_ai_orchestrator.common.models import (
    ControlPlaneVerdict,
    SideEffectClass,
    SideEffectLevel,
    SupervisorDecision,
    Task,
    TaskState,
    Triage,
)
from dual_ai_orchestrator.control_plane import (
    Action,
    ActionKind,
    CostSentinel,
    PermissionGate,
)
from dual_ai_orchestrator.persistence import EventStore, init_db

_CLOCK = lambda: datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


# --- fixtures / builders ----------------------------------------------------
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


def _sentinel(db, store, *, hard_budget: float) -> CostSentinel:
    return CostSentinel(
        db, store, project_id="p1", hard_budget=hard_budget,
        constitution_version=1, clock=_CLOCK,
    )


def _gate(store, cost_sentinel: CostSentinel | None = None) -> PermissionGate:
    return PermissionGate(store, cost_sentinel=cost_sentinel, clock=_CLOCK)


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


def _decision(triage: Triage, **kw) -> SupervisorDecision:
    base = dict(
        decision="proceed",
        why="because",
        missing_evidence="",
        required_validation="",
        allowed_actions=["a"],
        forbidden_shortcuts=[],
        confidence=0.9,
        escalate_to_human=(triage is Triage.ESCALATE_HUMAN),
        triage=triage,
    )
    base.update(kw)
    return SupervisorDecision(**base)


_ALL_TRIAGE = [Triage.AUTO_DECIDE, Triage.REQUEST_EVIDENCE, Triage.ESCALATE_HUMAN]


# --- Layer 1: hard guardrail (FORCE_ESCALATION) cannot be overridden --------
@pytest.mark.parametrize("suggested", _ALL_TRIAGE)
def test_force_escalation_overrides_any_ai_suggestion(suggested: Triage) -> None:
    # R8.2/31.5/31.6/31.7/31.8: gate FORCE_ESCALATION wins over any AI triage.
    sd = _decision(suggested)
    result = resolve_triage(
        sd, gate_verdict=ControlPlaneVerdict.FORCE_ESCALATION
    )
    assert result is Triage.ESCALATE_HUMAN


def test_ai_cannot_downgrade_a_forced_escalation() -> None:
    # The most adversarial case: Supervisor hallucinates AUTO_DECIDE for an
    # action the gate forces to escalate -> still ESCALATE_HUMAN (R31.8).
    sd = _decision(Triage.AUTO_DECIDE, escalate_to_human=False)
    assert (
        resolve_triage(sd, gate_verdict=ControlPlaneVerdict.FORCE_ESCALATION)
        is Triage.ESCALATE_HUMAN
    )


# --- Layer 1: R8.6 / R8.7 deterministic triggers ----------------------------
@pytest.mark.parametrize("suggested", _ALL_TRIAGE)
def test_nonconvergence_two_rounds_forces_escalation(suggested: Triage) -> None:
    sd = _decision(suggested)
    ctx = TriageContext(nonconvergence_rounds=2)
    assert resolve_triage(sd, context=ctx) is Triage.ESCALATE_HUMAN


def test_one_round_nonconvergence_does_not_escalate() -> None:
    sd = _decision(Triage.AUTO_DECIDE)
    ctx = TriageContext(nonconvergence_rounds=1)
    assert resolve_triage(sd, context=ctx) is Triage.AUTO_DECIDE


@pytest.mark.parametrize("suggested", _ALL_TRIAGE)
def test_ambiguous_outcome_forces_escalation(suggested: Triage) -> None:
    sd = _decision(suggested)
    ctx = TriageContext(side_effect_ambiguous_outcome=True)
    assert resolve_triage(sd, context=ctx) is Triage.ESCALATE_HUMAN


# --- Layer 2: adopt the Supervisor suggestion when no guardrail fires -------
@pytest.mark.parametrize("suggested", _ALL_TRIAGE)
def test_adopts_supervisor_suggestion_without_guardrail(suggested: Triage) -> None:
    sd = _decision(suggested)
    # ALLOW_EXECUTION verdict, no extra signals -> AI suggestion stands.
    assert (
        resolve_triage(sd, gate_verdict=ControlPlaneVerdict.ALLOW_EXECUTION)
        is suggested
    )


@pytest.mark.parametrize("suggested", _ALL_TRIAGE)
def test_reject_verdict_does_not_force_escalation(suggested: Triage) -> None:
    # Only FORCE_ESCALATION is a triage hard guardrail; REJECT/ALLOW/None defer
    # to the AI suggestion (design pseudocode branches on ESCALATE_HUMAN only).
    sd = _decision(suggested)
    assert (
        resolve_triage(sd, gate_verdict=ControlPlaneVerdict.REJECT_EXECUTION)
        is suggested
    )


@pytest.mark.parametrize("suggested", _ALL_TRIAGE)
def test_no_gate_verdict_defers_to_supervisor(suggested: Triage) -> None:
    sd = _decision(suggested)
    assert resolve_triage(sd) is suggested


# --- exhaustiveness: always exactly one of three classes --------------------
@pytest.mark.parametrize("suggested", _ALL_TRIAGE)
@pytest.mark.parametrize(
    "verdict",
    [
        None,
        ControlPlaneVerdict.ALLOW_EXECUTION,
        ControlPlaneVerdict.FORCE_ESCALATION,
        ControlPlaneVerdict.REJECT_EXECUTION,
        ControlPlaneVerdict.REQUEST_EVIDENCE,
    ],
)
@pytest.mark.parametrize("nonconv", [0, 1, 2, 5])
@pytest.mark.parametrize("ambiguous", [False, True])
def test_result_is_always_exactly_one_triage_class(
    suggested, verdict, nonconv, ambiguous
) -> None:
    sd = _decision(suggested)
    ctx = TriageContext(
        nonconvergence_rounds=nonconv, side_effect_ambiguous_outcome=ambiguous
    )
    result = resolve_triage(sd, gate_verdict=verdict, context=ctx)
    assert result in _ALL_TRIAGE
    # consistency with the two-layer rule
    if (
        verdict is ControlPlaneVerdict.FORCE_ESCALATION
        or nonconv >= 2
        or ambiguous
    ):
        assert result is Triage.ESCALATE_HUMAN
    else:
        assert result is suggested


# --- convenience wrapper reuses the real PermissionGate (task 7.1) ----------
def test_for_action_p4_publish_escalates_over_auto_decide(db, store) -> None:
    # Supervisor says AUTO_DECIDE, but publishing externally is unconditional
    # forced escalation -> ESCALATE_HUMAN (R31.7/31.8). Gate records its event.
    gate = _gate(store)
    sd = _decision(Triage.AUTO_DECIDE, escalate_to_human=False)
    res = resolve_triage_for_action(
        sd, gate=gate, action=_action(ActionKind.PUBLISH_EXTERNAL)
    )
    assert isinstance(res, TriageResolution)
    assert res.triage is Triage.ESCALATE_HUMAN
    assert res.gate_outcome.control_plane_verdict is ControlPlaneVerdict.FORCE_ESCALATION


def test_for_action_p0_read_keeps_supervisor_suggestion(db, store) -> None:
    gate = _gate(store)
    sd = _decision(Triage.AUTO_DECIDE)
    res = resolve_triage_for_action(
        sd, gate=gate, action=_action(ActionKind.READ_LEDGER)
    )
    assert res.triage is Triage.AUTO_DECIDE
    assert res.gate_outcome.control_plane_verdict is ControlPlaneVerdict.ALLOW_EXECUTION


def test_for_action_p2_within_budget_keeps_request_evidence(db, store) -> None:
    cs = _sentinel(db, store, hard_budget=100.0)
    gate = _gate(store, cs)
    sd = _decision(Triage.REQUEST_EVIDENCE)
    action = _action(
        ActionKind.CALL_MODEL, estimated_upper_bound=10.0, provider="openai", model="gpt-x"
    )
    res = resolve_triage_for_action(sd, gate=gate, action=action, task=_task())
    assert res.gate_outcome.control_plane_verdict is ControlPlaneVerdict.ALLOW_EXECUTION
    assert res.triage is Triage.REQUEST_EVIDENCE


def test_for_action_ambiguous_context_escalates_even_when_allowed(db, store) -> None:
    # Gate allows (P0), but R8.7 ambiguous outcome still forces escalation.
    gate = _gate(store)
    sd = _decision(Triage.AUTO_DECIDE)
    res = resolve_triage_for_action(
        sd,
        gate=gate,
        action=_action(ActionKind.READ_LEDGER),
        context=TriageContext(side_effect_ambiguous_outcome=True),
    )
    assert res.gate_outcome.control_plane_verdict is ControlPlaneVerdict.ALLOW_EXECUTION
    assert res.triage is Triage.ESCALATE_HUMAN
