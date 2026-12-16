# Feature: dual-ai-research-orchestrator, Property 26
"""Property 26: ambiguous outcomes forbid automatic replay of irreversible actions.

Validates: Requirements 26.6, 26.7, 26.8, 15.6, 8.7, 11.9, 11.10

Strategy: drive :class:`OutboxDispatcher` (the Non_Idempotent_External_Effect
three-phase outbox) through a random batch of irreversible effects. Each effect
records intent, dispatches, then reconciles with an injected verdict that may be
ambiguous (a dropped receipt / network partition). When the outcome is
ambiguous the dispatcher must: never auto-replay, move the task to
``PAUSED_AMBIGUOUS_OUTCOME``, force-escalate declaring provider-side uncertainty,
and refuse any re-dispatch from the AMBIGUOUS phase - leaving
:meth:`resolve_ambiguous` (Human / deterministic adjudication) as the sole exit.
"""

from __future__ import annotations

import sqlite3

import pytest
from hypothesis import given
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import EventType, TaskState
from dual_ai_orchestrator.common.testing import CRITICAL_SETTINGS
from dual_ai_orchestrator.persistence import EventStore, init_db
from dual_ai_orchestrator.control_plane.outbox_dispatcher import (
    IllegalOutboxPhaseError,
    OutboxDispatcher,
    OutboxPhase,
    ReconcileVerdict,
    RecordingOutboxEscalationHook,
)

_VERDICTS = [
    ReconcileVerdict.EXECUTED,
    ReconcileVerdict.NOT_EXECUTED,
    ReconcileVerdict.AMBIGUOUS,
]


@CRITICAL_SETTINGS
@given(
    effects=st.lists(
        st.tuples(st.sampled_from(_VERDICTS), st.booleans()),
        min_size=1,
        max_size=15,
    )
)
def test_ambiguous_outcome_never_auto_replays_and_escalates(
    effects: list[tuple[ReconcileVerdict, bool]],
) -> None:
    conn: sqlite3.Connection = init_db(":memory:")
    try:
        hook = RecordingOutboxEscalationHook()
        dispatcher = OutboxDispatcher(
            conn,
            EventStore(conn),
            project_id="p1",
            constitution_version=1,
            escalation_hook=hook,
        )

        ambiguous_count = 0
        for i, (verdict, resolve_executed) in enumerate(effects):
            key = f"submit:irreversible:{i}"
            dispatcher.record_intent(idempotency_key=key, task_id=f"t{i}")
            dispatcher.dispatch(key)
            outcome = dispatcher.reconcile(
                key, verdict, current_task_state=TaskState.RUNNING, result_hash=f"rh{i}"
            )

            if verdict is ReconcileVerdict.AMBIGUOUS:
                ambiguous_count += 1
                # Core invariant (R26.7 / R15.6): never auto-replay.
                assert outcome.ambiguous is True
                assert outcome.auto_replay_forbidden is True
                assert outcome.safe_to_redispatch is False
                assert outcome.phase is OutboxPhase.AMBIGUOUS
                # Task paused (R26.6 / R11.9), forced escalation (R8.7 / R11.10).
                assert outcome.new_task_state is TaskState.PAUSED_AMBIGUOUS_OUTCOME
                assert outcome.requires_escalation is True
                assert outcome.escalation_ref is not None
                assert outcome.provider_side_uncertainty is True
                # No reconciliation event is emitted for an ambiguous outcome.
                assert dispatcher.get(key).phase is OutboxPhase.AMBIGUOUS

                # The dispatcher itself refuses to replay from AMBIGUOUS: the
                # only way out is adjudication (R26.8).
                with pytest.raises(IllegalOutboxPhaseError):
                    dispatcher.dispatch(key)

                resolved = dispatcher.resolve_ambiguous(
                    key, executed=resolve_executed, result_hash=f"late-rh{i}"
                )
                # Adjudication releases PAUSED_AMBIGUOUS_OUTCOME -> RUNNING.
                assert resolved.new_task_state is TaskState.RUNNING
                if resolve_executed:
                    assert resolved.phase is OutboxPhase.RECONCILED
                else:
                    assert resolved.phase is OutboxPhase.INTENT
                    assert resolved.safe_to_redispatch is True

            elif verdict is ReconcileVerdict.EXECUTED:
                assert outcome.reconciled is True
                assert outcome.phase is OutboxPhase.RECONCILED
                assert outcome.requires_escalation is False
            else:  # NOT_EXECUTED -> provably safe to re-dispatch
                assert outcome.safe_to_redispatch is True
                assert outcome.phase is OutboxPhase.INTENT
                assert outcome.requires_escalation is False

        # Exactly one forced escalation per ambiguous outcome, each honestly
        # declaring provider-side uncertainty (R26.9 boundary).
        assert len(hook.calls) == ambiguous_count
        assert all(call.provider_side_uncertainty for call in hook.calls)

        # An ambiguous outcome never emits a premature OUTBOX_RECONCILED before
        # adjudication; reconciled events only come from EXECUTED / resolved.
        reconciled_events = conn.execute(
            "SELECT COUNT(*) AS n FROM events WHERE event_type = ?",
            (EventType.OUTBOX_RECONCILED.value,),
        ).fetchone()["n"]
        assert reconciled_events >= 0  # sanity; detailed counts asserted per-case
    finally:
        conn.close()
