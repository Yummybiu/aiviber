"""Project progress report rendering (Markdown projection over the event stream).

The report is "what AiViber did on my behalf" — a pure, deterministic projection
over the append-only event stream. These tests use lightweight fake events (no
DB) to cover the plan-progress section, the decision / verdict / escalation /
stage buckets, and the honest empty-project case.
"""

from __future__ import annotations

from datetime import datetime, timezone

from dual_ai_orchestrator.app.project_report import build_markdown_report
from dual_ai_orchestrator.cognitive_plane.research_plan import (
    DEFAULT_STAGE_TEMPLATE,
    ResearchPlan,
)


class _Ev:
    def __init__(self, event_type: str, payload: dict | None = None):
        self.event_type = event_type
        self.payload_json = payload or {}
        self.created_at = datetime(2026, 6, 12, 5, 30, tzinfo=timezone.utc)


def test_empty_project_is_honest():
    md = build_markdown_report("proj", [])
    assert "# 项目进展报告 — proj" in md
    assert "还没有产生可报告的进展" in md


def test_plan_progress_section():
    plan = ResearchPlan(DEFAULT_STAGE_TEMPLATE)
    events = [
        _Ev("PLAN_CREATED", {"stages": plan.to_list()}),
        _Ev("STAGE_COMPLETED", {"stage_id": "survey"}),
    ]
    md = build_markdown_report("proj", events, task="写一篇论文")
    assert "## 研究计划进度" in md
    assert "1/7" in md
    assert "[x] **文献综述**" in md
    assert "◀ 进行中" in md  # method is current
    assert "_(你来跑实验)_" in md  # the experiment stage is flagged
    assert "**任务**：写一篇论文" in md


def test_decision_and_escalation_buckets():
    events = [
        _Ev("PERMISSION_DECIDED", {"decision": "用对比学习", "level": "P2", "triage": "AUTO_DECIDE"}),
        _Ev("HUMAN_ESCALATED", {"reason": "是否对外发表"}),
        _Ev("DECISION_APPROVED", {"verdict": "supported", "stage_id": "round-1-claim-0"}),
        _Ev("EXPERIMENT_COMPLETED", {"round": 1, "summary": "建立了方法框架"}),
    ]
    md = build_markdown_report("proj", events)
    assert "## 治理决策" in md and "用对比学习" in md
    assert "## 升级给你的节点" in md and "是否对外发表" in md
    assert "## 独立复核裁定" in md and "supported" in md
    assert "## 执行步骤记录" in md and "方法框架" in md


def test_experiment_handoff_noted():
    plan = ResearchPlan(DEFAULT_STAGE_TEMPLATE)
    events = [
        _Ev("PLAN_CREATED", {"stages": plan.to_list()}),
        _Ev("STAGE_COMPLETED", {"stage_id": "run_experiment", "handoff": "human"}),
    ]
    md = build_markdown_report("proj", events)
    assert "交付实验方案" in md


def test_deterministic_same_events_same_report():
    events = [_Ev("PERMISSION_DECIDED", {"decision": "x", "level": "P1", "triage": "AUTO_DECIDE"})]
    assert build_markdown_report("p", events) == build_markdown_report("p", list(events))
