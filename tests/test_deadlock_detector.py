"""Unit tests for the cognitive Deadlock Detector (spec task 18.1, Req 18).

Covers, against a real on-disk SQLite database where persistence is involved:

* :meth:`DeadlockDetector.scan` detects each of the six R18.1 features and marks
  the situation as ``EPISTEMIC_DEADLOCK`` (R18.2); a healthy, progressing
  session yields no signal;
* the "similar text" feature uses a deterministic textual metric, not a model;
* :meth:`DeadlockDetector.break_deadlock` records the trigger to BOTH the
  Incident_Ledger and the Decision_Ledger (R18.5), applies the ordered R18.3
  break strategies, records a release to both ledgers when one resolves (R18.5),
  and escalates the dispute through the deduplicating EscalationGateway with
  category ``EPISTEMIC_DEADLOCK`` / ``NONCONVERGENCE`` when none resolve
  (R18.4 / R18.6).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from dual_ai_orchestrator.common.models import (
    CheckpointRef,
    EventType,
    TaskState,
)
from dual_ai_orchestrator.control_plane.deadlock_detector import (
    DEFAULT_BREAK_PLAN,
    BreakAttempt,
    BreakStrategy,
    CycleObservation,
    DeadlockDetector,
    DeadlockFeature,
    normalize_tokens,
    text_similarity,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationCategory,
    EscalationGateway,
)
from dual_ai_orchestrator.persistence import (
    EventStore,
    LedgerProjection,
    LedgerType,
    init_db,
)

_BASE_TS = datetime(2024, 8, 1, 9, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def detector(db: sqlite3.Connection) -> DeadlockDetector:
    gateway = EscalationGateway(EventStore(db))
    return DeadlockDetector(EventStore(db), gateway=gateway)


def _ckpt() -> CheckpointRef:
    return CheckpointRef(checkpoint_id="ckpt-1", session_id="s1", cycle_seq=2)


def _obs(seq: int, **overrides) -> CycleObservation:
    base = dict(
        seq=seq,
        artifact_count=seq + 1,  # progressing by default
        ledger_entry_count=seq + 1,
        executor_text=f"executor analysis round {seq} unique content {seq}",
        supervisor_text=f"supervisor review round {seq} distinct point {seq}",
        evidence_refs=tuple(f"ev{i}" for i in range(seq + 1)),
        task_state=TaskState.RUNNING,
        chosen_option=None,
        token_count=(seq + 1) * 100,
    )
    base.update(overrides)
    return CycleObservation(**base)


# --- deterministic text metric ----------------------------------------------
def test_text_similarity_is_deterministic_and_symmetric() -> None:
    a = "The cat sat on the mat"
    b = "the CAT sat on the MAT"
    assert text_similarity(a, b) == 1.0
    assert text_similarity(a, b) == text_similarity(b, a)
    assert text_similarity("alpha beta", "gamma delta") == 0.0
    assert text_similarity("", "") == 1.0
    assert text_similarity("x", "") == 0.0


def test_normalize_tokens_lowercases_and_dedups() -> None:
    assert normalize_tokens("Hello, hello WORLD!") == frozenset({"hello", "world"})


# --- scan: healthy session yields no signal ---------------------------------
def test_progressing_session_has_no_deadlock(detector: DeadlockDetector) -> None:
    obs = [_obs(i) for i in range(4)]
    assert detector.scan(obs, topic_id="decision-1") is None


def test_scan_needs_enough_history(detector: DeadlockDetector) -> None:
    # Fewer than the window -> cannot conclude a deadlock.
    assert detector.scan([_obs(0)], topic_id="d") is None


# --- scan: each of the six R18.1 features -----------------------------------
def test_detects_no_new_output(detector: DeadlockDetector) -> None:
    obs = [
        _obs(i, artifact_count=5, ledger_entry_count=9, token_count=100 + i)
        for i in range(3)
    ]
    signal = detector.scan(obs, topic_id="d")
    assert signal is not None
    assert signal.detected is True
    assert DeadlockFeature.NO_NEW_OUTPUT in signal.features
    assert signal.topic_id == "d"


def test_detects_repeated_text(detector: DeadlockDetector) -> None:
    # Executor repeats near-identical text; artifacts still advance so only the
    # repeated-text feature should fire.
    obs = [
        _obs(
            i,
            executor_text="we should choose option A because it is safer overall",
            supervisor_text=f"supervisor unique remark {i} number {i}",
        )
        for i in range(3)
    ]
    signal = detector.scan(obs, topic_id="d")
    assert signal is not None
    assert DeadlockFeature.REPEATED_TEXT in signal.features


def test_detects_no_new_evidence(detector: DeadlockDetector) -> None:
    obs = [
        _obs(i, evidence_refs=("ev0", "ev1"))  # never grows
        for i in range(3)
    ]
    signal = detector.scan(obs, topic_id="d")
    assert signal is not None
    assert DeadlockFeature.NO_NEW_EVIDENCE in signal.features


def test_detects_state_thrashing(detector: DeadlockDetector) -> None:
    states = [TaskState.RUNNING, TaskState.PENDING, TaskState.RUNNING, TaskState.PENDING]
    obs = [_obs(i, task_state=states[i]) for i in range(4)]
    signal = detector.scan(obs, topic_id="d", window=4)
    assert signal is not None
    assert DeadlockFeature.STATE_THRASHING in signal.features


def test_detects_option_oscillation(detector: DeadlockDetector) -> None:
    options = ["A", "B", "A", "B"]
    obs = [_obs(i, chosen_option=options[i]) for i in range(4)]
    signal = detector.scan(obs, topic_id="d", window=4)
    assert signal is not None
    assert DeadlockFeature.OPTION_OSCILLATION in signal.features


def test_detects_token_growth_no_progress(detector: DeadlockDetector) -> None:
    obs = [
        _obs(i, artifact_count=7, token_count=100 * (i + 1))  # tokens up, artifact same
        for i in range(3)
    ]
    signal = detector.scan(obs, topic_id="d")
    assert signal is not None
    assert DeadlockFeature.TOKEN_GROWTH_NO_PROGRESS in signal.features


def test_blank_text_is_not_repeated_text(detector: DeadlockDetector) -> None:
    # All-blank role text must not be mistaken for "repeated similar text",
    # while artifacts keep progressing so nothing else fires.
    obs = [_obs(i, executor_text="", supervisor_text="") for i in range(3)]
    assert detector.scan(obs, topic_id="d") is None


# --- break_deadlock: resolution path (R18.3 / R18.5) ------------------------
def _signal(detector: DeadlockDetector):
    obs = [_obs(i, artifact_count=5, ledger_entry_count=9) for i in range(3)]
    sig = detector.scan(obs, topic_id="topic-42")
    assert sig is not None
    return sig


def test_break_records_trigger_in_both_ledgers(
    detector: DeadlockDetector, db: sqlite3.Connection
) -> None:
    signal = _signal(detector)
    detector.break_deadlock(
        signal,
        project_id="p1",
        task_id="t1",
        session_id="s1",
        safe_resume_point=_ckpt(),
        attempts=[BreakAttempt(BreakStrategy.TIE_BREAKER, resolved=True)],
        created_at=_BASE_TS,
    )
    proj = LedgerProjection(db)
    decision = proj.project(LedgerType.DECISION, project_id="p1")
    incident = proj.project(LedgerType.INCIDENT, project_id="p1")
    # R18.5: trigger appears in BOTH ledgers.
    assert any(e.event_type == EventType.DEADLOCK_DETECTED for e in decision)
    assert any(e.event_type == EventType.DEADLOCK_DETECTED for e in incident)


def test_break_resolves_on_first_resolving_strategy(
    detector: DeadlockDetector, db: sqlite3.Connection
) -> None:
    signal = _signal(detector)
    outcome = detector.break_deadlock(
        signal,
        project_id="p1",
        task_id="t1",
        session_id="s1",
        safe_resume_point=_ckpt(),
        attempts=[
            BreakAttempt(BreakStrategy.SWITCH_SUPERVISOR_TO_VERIFIER, resolved=False),
            BreakAttempt(BreakStrategy.CONTEXT_REBUILD, resolved=True),
            BreakAttempt(BreakStrategy.TIE_BREAKER, resolved=True),
        ],
        created_at=_BASE_TS,
    )
    assert outcome.resolved is True
    assert outcome.escalated is False
    assert outcome.resolving_strategy == BreakStrategy.CONTEXT_REBUILD
    # Stops at the first resolving strategy (does not run the tie-breaker).
    assert len(outcome.attempts) == 2
    assert outcome.resolution_event is not None
    assert outcome.resolution_event.causation_id == outcome.trigger_event.event_id

    # R18.5: release recorded to both ledgers.
    proj = LedgerProjection(db)
    for ledger in (LedgerType.DECISION, LedgerType.INCIDENT):
        entries = proj.project(ledger, project_id="p1")
        assert any(e.event_type == EventType.DEADLOCK_RESOLVED for e in entries)
    # No escalation incident was created.
    incident = proj.project(LedgerType.INCIDENT, project_id="p1")
    assert not any(e.event_type == EventType.INCIDENT_CREATED for e in incident)


# --- break_deadlock: escalation path (R18.4 / R18.6) ------------------------
def test_unbroken_deadlock_escalates_via_gateway(
    detector: DeadlockDetector, db: sqlite3.Connection
) -> None:
    signal = _signal(detector)
    outcome = detector.break_deadlock(
        signal,
        project_id="p1",
        task_id="t1",
        session_id="s1",
        safe_resume_point=_ckpt(),
        attempts=[BreakAttempt(s, resolved=False) for s in DEFAULT_BREAK_PLAN],
        created_at=_BASE_TS,
    )
    assert outcome.resolved is False
    assert outcome.escalated is True
    assert outcome.escalation_outcome is not None
    assert outcome.escalation_outcome.is_new is True
    assert outcome.escalation_outcome.target_state == TaskState.PAUSED_NEEDS_HUMAN

    proj = LedgerProjection(db)
    incident = proj.project(LedgerType.INCIDENT, project_id="p1")
    created = [e for e in incident if e.event_type == EventType.INCIDENT_CREATED]
    assert len(created) == 1


def test_default_attempts_escalate(detector: DeadlockDetector) -> None:
    # Omitting attempts uses the default plan (no resolution) -> escalates.
    signal = _signal(detector)
    outcome = detector.break_deadlock(
        signal,
        project_id="p1",
        task_id="t1",
        session_id="s1",
        safe_resume_point=_ckpt(),
        created_at=_BASE_TS,
    )
    assert outcome.escalated is True
    assert len(outcome.attempts) == len(DEFAULT_BREAK_PLAN)
    assert all(not a.resolved for a in outcome.attempts)


def test_repeat_deadlock_escalation_is_deduplicated(
    detector: DeadlockDetector, db: sqlite3.Connection
) -> None:
    # Two unbroken deadlocks on the same topic -> one Incident, one suppression.
    sig1 = _signal(detector)
    first = detector.break_deadlock(
        sig1,
        project_id="p1",
        task_id="t1",
        session_id="s1",
        safe_resume_point=_ckpt(),
        created_at=_BASE_TS,
    )
    sig2 = _signal(detector)
    second = detector.break_deadlock(
        sig2,
        project_id="p1",
        task_id="t1",
        session_id="s1",
        safe_resume_point=_ckpt(),
        created_at=_BASE_TS,
    )
    assert first.escalation_outcome.is_new is True
    assert second.escalation_outcome.is_new is False
    assert (
        first.escalation_outcome.incident_id == second.escalation_outcome.incident_id
    )

    proj = LedgerProjection(db)
    incident = proj.project(LedgerType.INCIDENT, project_id="p1")
    created = [e for e in incident if e.event_type == EventType.INCIDENT_CREATED]
    suppressed = [
        e for e in incident if e.event_type == EventType.INCIDENT_DUPLICATE_SUPPRESSED
    ]
    assert len(created) == 1
    assert len(suppressed) == 1


def test_nonconvergence_category_is_accepted(detector: DeadlockDetector) -> None:
    signal = _signal(detector)
    outcome = detector.break_deadlock(
        signal,
        project_id="p1",
        task_id="t1",
        session_id="s1",
        safe_resume_point=_ckpt(),
        escalation_category=EscalationCategory.NONCONVERGENCE,
        created_at=_BASE_TS,
    )
    assert outcome.escalated is True
    assert (
        outcome.escalation_outcome.incident_package.failure_category
        == EscalationCategory.NONCONVERGENCE.value
    )


def test_invalid_escalation_category_rejected(detector: DeadlockDetector) -> None:
    signal = _signal(detector)
    with pytest.raises(ValueError):
        detector.break_deadlock(
            signal,
            project_id="p1",
            task_id="t1",
            session_id="s1",
            safe_resume_point=_ckpt(),
            escalation_category=EscalationCategory.OPERATIONAL_FAULT,
            created_at=_BASE_TS,
        )


def test_escalation_requires_gateway(db: sqlite3.Connection) -> None:
    detector = DeadlockDetector(EventStore(db), gateway=None)
    obs = [_obs(i, artifact_count=5, ledger_entry_count=9) for i in range(3)]
    signal = detector.scan(obs, topic_id="t")
    assert signal is not None
    with pytest.raises(ValueError):
        detector.break_deadlock(
            signal,
            project_id="p1",
            task_id="t1",
            session_id="s1",
            safe_resume_point=_ckpt(),
        )
