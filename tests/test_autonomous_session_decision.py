"""Decision-fork governance in the web AutonomousSession (request_decision).

The web Auto tab's Executor can now raise a structured decision request at a
method/design fork; the session packages it into a canonical DecisionRequest,
runs it past the cross-family Supervisor and the deterministic two-layer triage
(the PermissionGate level overrides the AI's suggestion — P3/P4 force-escalate),
and feeds the governed verdict back to the Executor. These tests cover the three
triage outcomes plus the DecisionRequest coercion of thin/rich tool args.
"""

from __future__ import annotations

import json

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.common.models import ProviderRef, Triage
from dual_ai_orchestrator.control_plane.escalation_gateway import EscalationGateway
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


def _supervisor_json(decision: str, triage: Triage, *, missing: str = "") -> str:
    return json.dumps(
        {
            "decision": decision,
            "why": "依据当前证据与项目优先级",
            "missing_evidence": missing,
            "required_validation": "",
            "allowed_actions": [decision],
            "forbidden_shortcuts": [],
            "confidence": 0.8,
            "escalate_to_human": triage is Triage.ESCALATE_HUMAN,
            "triage": triage.value,
        }
    )


def _session_with_supervisor(supervisor_responses: list[str]) -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s.task = "推进跨域动作识别论文"
    s.workspace_dir = "."
    s.project_id = "autonomous"
    s.backend = "fake"
    s._req_executor_model = None
    s.executor_model = "exec"
    s.supervisor_model = "deepseek"
    s._supervisor_ref = ProviderRef(provider="deepseek", model="deepseek-v4")
    s._executor_ref = ProviderRef(provider="kiro", model="claude-sonnet-4.6")
    s._state = _SessionState()
    s._last_review = ""

    import threading

    s._stop_event = threading.Event()
    events = EventStore(init_db(":memory:"))
    s._event_store = events
    s._escalation_gateway = EscalationGateway(events)
    s._supervisor_role = SupervisorRole(
        FakeProviderAdapter(scripted_responses=supervisor_responses)
    )
    s._emitted: list[dict] = []
    s._emit = s._emitted.append  # type: ignore[method-assign]
    return s


# --- DecisionRequest coercion ----------------------------------------------
def test_thin_args_coerced_with_honest_placeholders():
    s = _session_with_supervisor([])
    dr = s._build_decision_request({"decision_to_make": "用对比学习还是知识蒸馏？"})
    assert dr.decision_to_make.startswith("用对比学习")
    # missing optional fields are honestly marked, never fabricated
    assert dr.reversibility == "(执行者未提供)"
    assert dr.options, "must always have at least one option"


def test_rich_args_flow_through():
    s = _session_with_supervisor([])
    dr = s._build_decision_request({
        "decision_to_make": "是否换数据集？",
        "options": [{"option_id": "A", "description": "保持现数据集"},
                    {"option_id": "B", "description": "换更大的数据集"}],
        "evidence_per_option": {"A": "现成可用", "B": "覆盖更广"},
        "reversibility": "可逆：换回来即可",
        "recommended_choice": "B",
    })
    assert len(dr.options) == 2
    assert dr.evidence_per_option == {"A": "现成可用", "B": "覆盖更广"}
    assert dr.reversibility.startswith("可逆")


# --- three triage outcomes --------------------------------------------------
def test_low_risk_decision_auto_decides_and_returns_verdict():
    s = _session_with_supervisor([_supervisor_json("选择对比学习", Triage.AUTO_DECIDE)])
    out = s._handle_decision({
        "decision_to_make": "方法上用对比学习还是知识蒸馏？",
        "options": [{"option_id": "A", "description": "对比学习"},
                    {"option_id": "B", "description": "知识蒸馏"}],
        "reversibility": "可逆：换方法重训即可，不影响已有产物",
        "recommended_choice": "A",
    })
    assert "自动通过" in out
    assert "对比学习" in out
    verdicts = [e for e in s._emitted if e["type"] == "decision_verdict"]
    assert verdicts and verdicts[0]["triage"] == "AUTO_DECIDE"
    # auto-decide must NOT stop the loop
    assert not s._stop_event.is_set()


def test_unclassifiable_irreversible_fork_still_escalates():
    # A reversible declaration is what enables self-decide; without it (or with an
    # explicit irreversible signal) an unclassifiable fork stays fail-safe P3.
    s = _session_with_supervisor([_supervisor_json("就这么定", Triage.AUTO_DECIDE)])
    out = s._handle_decision({
        "decision_to_make": "要不要采用这个全新的整体架构？",
        "reversibility": "不可逆：一旦改了很难回退",
    })
    assert "升级人工" in out
    assert s._stop_event.is_set()


def test_irreversible_decision_escalates_even_if_supervisor_says_auto():
    # The Supervisor "suggests" auto-publish, but publishing is P4 → the
    # deterministic gate forces escalation; the AI cannot bypass it. Note the
    # Executor even *claims* reversibility, which must NOT downgrade a real P4.
    s = _session_with_supervisor([_supervisor_json("现在就发表", Triage.AUTO_DECIDE)])
    out = s._handle_decision({
        "decision_to_make": "是否现在就把论文对外公开发表投稿？",
        "options": [{"option_id": "A", "description": "现在发表"},
                    {"option_id": "B", "description": "再复核一轮"}],
        "reversibility": "可逆",  # adversarial: must be ignored for a real P4 keyword
        "recommended_choice": "A",
    })
    assert "升级人工" in out
    assert s._stop_event.is_set(), "an escalated decision must stop the loop"
    esc = [e for e in s._emitted if e["type"] == "escalation"]
    assert esc and esc[0].get("incident_id"), "escalation must raise an Incident"


def test_request_evidence_when_supervisor_wants_more_and_not_forced():
    s = _session_with_supervisor([
        _supervisor_json("暂缓，先补证据", Triage.REQUEST_EVIDENCE, missing="缺少消融实验结果")
    ])
    out = s._handle_decision({
        "decision_to_make": "结果章节是否就按当前结论定稿？",
        "options": [{"option_id": "A", "description": "定稿"},
                    {"option_id": "B", "description": "补消融"}],
        "reversibility": "可逆：定稿后仍可修改",
    })
    assert "补充证据" in out
    assert "消融" in out
    verdicts = [e for e in s._emitted if e["type"] == "decision_verdict"]
    assert verdicts and verdicts[0]["triage"] == "REQUEST_EVIDENCE"
    assert not s._stop_event.is_set()


def test_supervisor_failure_fail_safe_escalates():
    # Empty scripted responses → SupervisorRole raises → fail-safe escalate.
    s = _session_with_supervisor([])
    out = s._handle_decision({"decision_to_make": "随便一个决策"})
    assert "升级人工" in out
    assert s._stop_event.is_set()
