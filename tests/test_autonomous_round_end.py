"""Round-end termination logic (`_evaluate_round_end`) — extracted from the loop.

Locks the two termination regimes after the loop was split out of the ~160-line
`_autonomous_loop`:

* plan-driven: completion is governed by the plan (all stages done), not a single
  round's Supervisor APPROVED; APPROVED mid-plan keeps going.
* legacy (no plan): a Supervisor APPROVED ends the run, REVISION continues until
  max rounds.
"""

from __future__ import annotations

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState
from dual_ai_orchestrator.cognitive_plane.research_plan import (
    DEFAULT_STAGE_TEMPLATE,
    PlanState,
    ResearchPlan,
)


def _session(plan_state) -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s.max_rounds = 3
    s._state = _SessionState()
    s._plan_state = plan_state
    s._emitted = []
    s._emit = s._emitted.append  # type: ignore[method-assign]
    # _escalate_to_human records an event + emits; stub the record to avoid db.
    s._record_event = lambda *a, **k: None  # type: ignore[method-assign]
    return s


def _no_plan():
    return PlanState(plan=None)


def _plan(completed):
    plan = ResearchPlan(DEFAULT_STAGE_TEMPLATE)
    from dual_ai_orchestrator.cognitive_plane.research_plan import derive_plan_state

    class _E:
        def __init__(s, t, p):
            s.event_type, s.payload_json = t, p
    evs = [_E("PLAN_CREATED", {"stages": plan.to_list()})]
    for sid in completed:
        evs.append(_E("STAGE_COMPLETED", {"stage_id": sid}))
    return derive_plan_state(evs)


# --- legacy (no plan) -------------------------------------------------------
def test_legacy_approved_stops():
    s = _session(_no_plan())
    assert s._evaluate_round_end(1, "APPROVED: 很好") is True
    assert any(e["type"] == "done" and e["ok"] for e in s._emitted)


def test_legacy_revision_continues_until_max():
    s = _session(_no_plan())
    assert s._evaluate_round_end(1, "REVISION_NEEDED: 改") is False  # keep looping
    assert s._evaluate_round_end(3, "REVISION_NEEDED: 改") is True   # hit max → stop
    dones = [e for e in s._emitted if e["type"] == "done"]
    assert dones and dones[-1]["ok"] is False


def test_legacy_escalate_stops():
    s = _session(_no_plan())
    assert s._evaluate_round_end(1, "ESCALATE: 风险") is True
    assert any(e["type"] == "escalation" for e in s._emitted)


# --- plan-driven ------------------------------------------------------------
def test_plan_unfinished_approved_keeps_going():
    s = _session(_plan(["survey"]))  # 1/7 done, not finished
    assert s._evaluate_round_end(1, "APPROVED: 本轮可接受") is False
    assert not any(e["type"] == "done" for e in s._emitted)


def test_plan_finished_stops_ok():
    all_ids = [st.stage_id for st in DEFAULT_STAGE_TEMPLATE]
    s = _session(_plan(all_ids))  # every stage complete → finished
    assert s._evaluate_round_end(2, "APPROVED") is True
    done = [e for e in s._emitted if e["type"] == "done"]
    assert done and done[0]["ok"] is True
    assert "全部阶段已完成" in done[0]["message"]


def test_plan_driven_max_rounds_stops_but_resumable_message():
    s = _session(_plan(["survey"]))
    assert s._evaluate_round_end(3, "APPROVED") is True  # max rounds
    done = [e for e in s._emitted if e["type"] == "done"]
    assert done and done[0]["ok"] is False
    assert "已完成 1/7 个阶段" in done[0]["message"]
    assert "重新运行项目即可继续" in done[0]["message"]


def test_plan_driven_escalate_stops():
    s = _session(_plan(["survey"]))
    assert s._evaluate_round_end(1, "ESCALATE: 需要人工") is True
    assert any(e["type"] == "escalation" for e in s._emitted)
