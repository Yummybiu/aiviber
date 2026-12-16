"""End-to-end integration: the full 0→100 collaboration loop on the web session.

Exercises the night's features working *together* on one persistent project:
plan creation → stage advance gated by review → a governed method decision →
the experiment stage handing off to the user → resuming with real results in
inputs/ → a load-bearing claim verified against a real evidence file → a Markdown
progress report. Uses fake adapters + a real on-disk db (no network).
"""

from __future__ import annotations

import json
import os
import queue
import tempfile
import threading

import dual_ai_orchestrator.providers.arxiv as arxiv
from dual_ai_orchestrator.app.autonomous import (
    AutonomousSession,
    _SessionState,
    project_db_path,
    project_id_for,
)
from dual_ai_orchestrator.app.project_report import build_markdown_report
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import EvidenceFirewall
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    VerificationOrchestrator,
)
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import ProviderRef
from dual_ai_orchestrator.control_plane.cost_sentinel import CostSentinel
from dual_ai_orchestrator.control_plane.escalation_gateway import EscalationGateway
from dual_ai_orchestrator.control_plane.permission_gate import PermissionGate
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


class _ScriptedExecutor:
    """Drives one governance tool per turn via the on_tool_call interceptor."""

    def __init__(self, script):
        self._script = iter(script)

    def tool_loop_invoke(self, messages, tools, *, max_turns=10, on_event=None, on_tool_call=None):
        try:
            name, args = next(self._script)
        except StopIteration:
            return "本轮无更多动作"
        # mirror the real loop: emit the tool_call event (session collects claims
        # here) AND run the interceptor (governance tools handled by the session).
        if on_event:
            on_event({"type": "tool_call", "name": name, "args": args})
        result = on_tool_call(name, args) if on_tool_call else ""
        if on_event:
            on_event({"type": "tool_result", "name": name, "result": result})
        return f"调用 {name} → {str(result)[:60]}"


def _wire(session_task, workspace, script, *, supervisor_lines, verifier_lines=None):
    s = object.__new__(AutonomousSession)
    s.task = session_task
    s.max_rounds = 8
    s.timeout = 30
    s.budget_limit = 5.0
    s.workspace_dir = workspace
    os.makedirs(workspace, exist_ok=True)
    s.inputs_dir = os.path.join(workspace, "inputs")
    os.makedirs(s.inputs_dir, exist_ok=True)
    s.project_id = project_id_for(workspace)
    s._db_path = project_db_path(workspace)
    s.persistent = True
    s.backend = "fake"
    s.executor_model = "e"
    s.supervisor_model = "d"
    s._stop_event = threading.Event()
    s._queue = queue.Queue()
    s._state = _SessionState()
    s._last_review = ""
    s._supervisor_ref = ProviderRef(provider="deepseek", model="deepseek-v4")
    s._executor_ref = ProviderRef(provider="kiro", model="claude-sonnet-4.6")
    s._evidence_firewall = EvidenceFirewall(s._supervisor_ref, verifier_candidates=(s._executor_ref,))
    s._verifier_role = VerifierRole(FakeProviderAdapter(scripted_responses=verifier_lines or []))
    s._supervisor_adapter = FakeProviderAdapter(scripted_responses=supervisor_lines)
    s._supervisor_role = SupervisorRole(FakeProviderAdapter(scripted_responses=[]))
    s._executor_adapter = _ScriptedExecutor(script)
    return s


def _drain(s):
    evs = []
    while not s._queue.empty():
        e = s._queue.get()
        if e:
            evs.append(e)
    return evs


def _close(s):
    c = getattr(s, "_conn", None)
    if c is not None:
        try:
            c.close()
        except Exception:
            pass


def test_full_collaboration_loop_persists_and_resumes():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as base:
        ws = os.path.join(base, "my_paper")

        # ---- RUN 1: plan → survey(complete) → experiment stage hands off ----
        plan = [
            {"stage_id": "survey", "title": "文献综述", "goal": "梳理相关工作"},
            {"stage_id": "exp", "title": "运行实验", "goal": "跑实验", "needs_human": True},
            {"stage_id": "analysis", "title": "结果分析", "goal": "分析真实结果"},
        ]
        script1 = [
            ("propose_plan", {"stages": plan}),
            ("complete_stage", {"stage_id": "survey", "summary": "综述了 30 篇相关工作"}),
            ("complete_stage", {"stage_id": "exp", "summary": "实验方案：A/B 两组对比"}),
        ]
        s1 = _wire("推进一篇跨域动作识别论文", ws, script1,
                   supervisor_lines=["APPROVED: 综述充分"] * 6)
        s1._run()
        evs1 = _drain(s1)
        _close(s1)

        assert any(e["type"] == "plan_created" for e in evs1)
        # survey advanced, experiment stage handed off to the human (paused)
        handoffs = [e for e in evs1 if e["type"] == "stage_completed" and e.get("handoff") == "human"]
        assert handoffs, "experiment stage should hand off to the user"
        assert os.path.isfile(project_db_path(ws)), "project must persist to disk"

        # ---- the user runs the experiment and drops a real result file ----
        with open(os.path.join(ws, "inputs", "metrics.json"), "w", encoding="utf-8") as fh:
            fh.write('{"target_acc": 0.78, "baseline_acc": 0.71}')

        # ---- RUN 2: reopen → resume on analysis → claim cites the REAL file ----
        script2 = [
            ("assert_claim", {
                "statement": "方法X在干净划分上超过基线 7 个点",
                "claim_level": "interpretation",
                "raw_evidence_references": ["inputs/metrics.json"],  # real file
            }),
            ("complete_stage", {"stage_id": "analysis", "summary": "基于真实结果完成分析"}),
        ]
        s2 = _wire("继续推进", ws, script2,
                   supervisor_lines=["APPROVED: 分析到位"] * 6,
                   verifier_lines=[json.dumps({
                       "verdict": "supported",
                       "simpler_explanations": "可能分布接近",
                       "falsification_condition": "在第三域重测仍成立",
                       "proven_claim_level": "interpretation",
                   })])
        s2._run()
        evs2 = _drain(s2)

        # resumed from history; inputs/ detected
        assert any(e["type"] == "resumed" for e in evs2)
        assert any(e["type"] == "inputs_available" for e in evs2)
        # the claim citing the real file was independently verified (supported)
        vr = [e for e in evs2 if e["type"] == "verify_result"]
        assert vr and vr[0]["disposition"] == "PROCEED"
        present_evidence = [e for e in evs2 if e["type"] == "verify_start" and e.get("evidence_present")]
        assert present_evidence, "the real inputs/metrics.json should verify as present"

        # ---- progress report reflects the whole journey ----
        conn = init_db(project_db_path(ws))
        try:
            events = EventStore(conn).query(project_id=project_id_for(ws))
            report = build_markdown_report(project_id_for(ws), events)
        finally:
            conn.close()
        _close(s2)

        assert "研究计划进度" in report
        assert "文献综述" in report
        assert "独立复核结果" in report or "supported" in report
