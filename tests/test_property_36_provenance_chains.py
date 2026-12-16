# Feature: dual-ai-research-orchestrator, Property 36
"""Property 36: the three provenance chains are complete.

Validates: Requirements 33.5, 19.9, 29.2

Strategy: build a random event stream that records claims (each backed by
``result_hashes`` linked to Artifacts), model-cost events (each carrying a
``task_id``) and arbitrary state-change events (each carrying ``actor_id`` +
``causation_id`` + a bound ``constitution_version``). Then assert all three
provenance chains hold:

* claim -> ``result_hash`` -> Artifact (R33.5);
* cost event -> ``task_id`` (R33.5);
* state change -> ``actor_id`` + ``causation_id`` (R33.5 / R19.9), and every
  event is bound to its effective ``constitution_version`` (R29.2).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from dual_ai_orchestrator.common.models import Event, EventType
from dual_ai_orchestrator.common.testing import COMMON_SETTINGS
from dual_ai_orchestrator.persistence import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.persistence.ledger_projection import LedgerProjection

_BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)
_COST_EVENT_TYPES = [
    EventType.MODEL_CALL_RESERVED,
    EventType.MODEL_CALL_SETTLED,
    EventType.BUDGET_THRESHOLD_CROSSED,
    EventType.MODEL_ROUTED,
]


def _append(
    store: EventStore,
    *,
    event_id: str,
    seq: int,
    event_type: EventType,
    payload: dict,
    task_id: str | None,
    actor_id: str,
    causation_id: str | None,
    constitution_version: int,
) -> Event:
    event = Event(
        event_id=event_id,
        project_id="p1",
        task_id=task_id,
        event_type=event_type,
        payload_json=payload,
        created_at=_BASE + timedelta(seconds=seq),
        actor_type="control_plane",
        actor_id=actor_id,
        constitution_version=constitution_version,
        correlation_id="corr",
        causation_id=causation_id,
    )
    store.append(event)
    return event


@COMMON_SETTINGS
@given(
    n_claims=st.integers(min_value=1, max_value=6),
    cost_specs=st.lists(
        st.tuples(st.sampled_from(_COST_EVENT_TYPES), st.sampled_from(["t1", "t2", "t3"])),
        min_size=1,
        max_size=8,
    ),
    constitution_version=st.integers(min_value=1, max_value=5),
)
def test_three_provenance_chains_are_complete(
    n_claims: int, cost_specs: list[tuple[EventType, str]], constitution_version: int
) -> None:
    conn: sqlite3.Connection = init_db(":memory:")
    try:
        store = EventStore(conn)
        projection = LedgerProjection(conn)
        seq = 0

        # --- claim -> result_hash -> Artifact chain ------------------------
        for i in range(n_claims):
            claim_id = f"claim{i}"
            result_hash = f"rh{i}"
            artifact_id = f"art{i}"
            # Event recording the claim with its supporting evidence hash.
            _append(
                store,
                event_id=f"claim-evt-{i}",
                seq=seq,
                event_type=EventType.EXPERIMENT_COMPLETED,
                payload={"claim_ids": [claim_id], "result_hashes": [result_hash]},
                task_id=f"task{i}",
                actor_id="executor-x",
                causation_id=None,
                constitution_version=constitution_version,
            )
            seq += 1
            # Event linking the result_hash to its Artifact.
            _append(
                store,
                event_id=f"art-evt-{i}",
                seq=seq,
                event_type=EventType.EXPERIMENT_COMPLETED,
                payload={"result_hash": result_hash, "artifact_id": artifact_id},
                task_id=f"task{i}",
                actor_id="executor-x",
                causation_id=f"claim-evt-{i}",
                constitution_version=constitution_version,
            )
            seq += 1

            assert projection.trace_claim_to_artifact(claim_id) == [artifact_id]

        # A claim with no recorded evidence has no Artifact provenance.
        assert projection.trace_claim_to_artifact("claim-unknown") == []

        # --- cost -> task_id chain -----------------------------------------
        cost_event_ids: list[str] = []
        for j, (event_type, task_id) in enumerate(cost_specs):
            event = _append(
                store,
                event_id=f"cost-{j}",
                seq=seq,
                event_type=event_type,
                payload={"actual_cost": j},
                task_id=task_id,
                actor_id="cost_sentinel",
                causation_id=None,
                constitution_version=constitution_version,
            )
            seq += 1
            cost_event_ids.append(event.event_id)
            assert projection.trace_cost_to_task(event.event_id) == task_id

        # A non-cost event is rejected by the cost trace (chain stays typed).
        with pytest.raises(ValueError):
            projection.trace_cost_to_task("claim-evt-0")

        # --- state change -> actor_id + causation_id chain (+ R29.2) -------
        state_event = _append(
            store,
            event_id="state-evt",
            seq=seq,
            event_type=EventType.STATE_TRANSITION_REJECTED,
            payload={"reason": "precondition_mismatch"},
            task_id="task0",
            actor_id="side_effect_guard",
            causation_id="claim-evt-0",
            constitution_version=constitution_version,
        )
        provenance = projection.trace_state_change_to_actor(state_event.event_id)
        assert provenance.actor_id == "side_effect_guard"
        assert provenance.causation_id == "claim-evt-0"

        # R29.2: every event is bound to the effective constitution_version.
        for event in store.query():
            assert event.constitution_version == constitution_version
    finally:
        conn.close()
