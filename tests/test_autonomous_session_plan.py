"""Research-plan stage driver in the web AutonomousSession (论文阶段规划器).

The web Auto tab drives a project 0→100 along AI-proposed research stages whose
state is derived from the append-only event stream. These tests cover: proposing
a plan (PLAN_CREATED + first stage becomes current), advancing a stage only when
the completion clears independent review (复核把关), refusing to skip stages, and
the experiment stage handing off to the user (deliver plan → pause).
"""

from __future__ import annotations

import threading

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState
from dual_ai_orchestrator.cognitive_plane.research_plan import (
    DEFAULT_STAGE_TEMPLATE,
    ResearchPlan,
    derive_plan_state,
)
from dual_ai_orchestrator.common.models import EventType
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


def _session(supervisor_responses: list[str] | None = None) -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s.task = "推进一篇跨域动作识别论文"
    s.workspace_dir = "."
    s.project_id = "autonomous"
    s._state = _SessionState()
    s._last_review = ""
    s._stop_event = threading.Event()
    s._event_store = EventStore(init_db(":memory:"))
    s._supervisor_adapter = FakeProviderAdapter(
        scripted_responses=supervisor_responses or ["APPROVED: 阶段目标已达成"]
    )
    s._emitted: list[dict] = []
    s._emit = s._emitted.append  # type: ignore[method-assign]
    s._refresh_plan_state()
    return s


# --- propose_plan -----------------------------------------------------------
def test_propose_plan_records_event_and_sets_first_stage_current():
    s = _session()
    out = s._handle_propose_plan({
        "stages": [
            {"stage_id": "survey", "title": "文献综述", "goal": "梳理相关工作"},
            {"stage_id": "method", "title": "方法设计", "goal": "设计方法"},
        ]
    })
    assert "研究计划已登记" in out
    # PLAN_CREATED is in the durable stream → re-derivable
    st = derive_plan_state(s._all_events())
    assert st.has_plan
    assert st.current_stage.stage_id == "survey"
    assert s._plan_state.current_stage.stage_id == "survey"


def test_propose_plan_ignored_when_plan_exists():
    s = _session()
    s._handle_propose_plan({"stages": [{"stage_id": "a", "title": "A", "goal": "g"}]})
    out = s._handle_propose_plan({"stages": [{"stage_id": "b", "title": "B", "goal": "g"}]})
    assert "计划已存在" in out
    assert s._plan_state.current_stage.stage_id == "a"


def test_bad_proposal_falls_back_to_default_template():
    s = _session()
    s._handle_propose_plan({"stages": []})
    assert len(s._plan_state.plan.stages) == len(DEFAULT_STAGE_TEMPLATE)


# --- complete_stage gating --------------------------------------------------
def test_complete_stage_advances_only_when_review_approves():
    s = _session(supervisor_responses=["APPROVED: 综述充分"])
    s._handle_propose_plan({"stages": [
        {"stage_id": "survey", "title": "文献综述", "goal": "梳理"},
        {"stage_id": "method", "title": "方法设计", "goal": "设计"},
    ]})
    out = s._handle_complete_stage({"stage_id": "survey", "summary": "综述了 30 篇相关工作"})
    assert "阶段完成" in out
    assert s._plan_state.current_stage.stage_id == "method"
    assert "survey" in s._plan_state.completed_stage_ids


def test_complete_stage_blocked_when_review_rejects():
    s = _session(supervisor_responses=["REVISION: 综述缺少最新工作"])
    s._handle_propose_plan({"stages": [
        {"stage_id": "survey", "title": "文献综述", "goal": "梳理"},
        {"stage_id": "method", "title": "方法设计", "goal": "设计"},
    ]})
    out = s._handle_complete_stage({"stage_id": "survey", "summary": "只看了 3 篇"})
    assert "未通过复核" in out
    # still on survey; no STAGE_COMPLETED recorded
    assert s._plan_state.current_stage.stage_id == "survey"
    assert any(e["type"] == "stage_blocked" for e in s._emitted)


def test_cannot_skip_to_a_later_stage():
    s = _session()
    s._handle_propose_plan({"stages": [
        {"stage_id": "survey", "title": "文献综述", "goal": "梳理"},
        {"stage_id": "method", "title": "方法设计", "goal": "设计"},
    ]})
    out = s._handle_complete_stage({"stage_id": "method", "summary": "x"})
    assert "阶段不匹配" in out
    assert s._plan_state.current_stage.stage_id == "survey"


def test_reviewer_failure_fails_closed_stage_not_advanced():
    # empty supervisor responses → invoke returns empty → REVISION fail-closed
    s = _session(supervisor_responses=[""])
    s._handle_propose_plan({"stages": [
        {"stage_id": "survey", "title": "文献综述", "goal": "梳理"},
        {"stage_id": "method", "title": "方法设计", "goal": "设计"},
    ]})
    out = s._handle_complete_stage({"stage_id": "survey", "summary": "done"})
    assert "未通过复核" in out
    assert s._plan_state.current_stage.stage_id == "survey"


# --- experiment stage handoff -----------------------------------------------
def test_experiment_stage_completion_pauses_for_user():
    s = _session()
    s._handle_propose_plan({"stages": [
        {"stage_id": "exp", "title": "运行实验", "goal": "跑实验", "needs_human": True},
        {"stage_id": "analysis", "title": "分析", "goal": "分析结果"},
    ]})
    out = s._handle_complete_stage({"stage_id": "exp", "summary": "实验方案：跑 A/B 两组..."})
    assert "挂起等待用户" in out
    assert s._stop_event.is_set(), "experiment stage must pause for the user to run it"
    # stage marked done (plan delivered) and an escalation/handoff surfaced
    assert "exp" in s._plan_state.completed_stage_ids
    assert any(e["type"] == "stage_completed" and e.get("handoff") == "human"
               for e in s._emitted)
    assert any(e["type"] == "escalation" for e in s._emitted)


# --- stage prompt prefix ----------------------------------------------------
def test_stage_prefix_asks_for_plan_when_none():
    s = _session()
    assert "propose_plan" in s._stage_prompt_prefix()


def test_stage_prefix_scopes_to_current_stage():
    s = _session()
    s._handle_propose_plan({"stages": [
        {"stage_id": "survey", "title": "文献综述", "goal": "梳理相关工作"},
    ]})
    prefix = s._stage_prompt_prefix()
    assert "文献综述" in prefix
    assert "complete_stage" in prefix
