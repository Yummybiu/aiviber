"""Web-supplied constitution anchors actually reach the system (the UX gap fix).

Deep-dive UX finding: the web Auto tab never collected the project's
central_question / primary_claim, so _default_constitution always used "(未指定)"
placeholders — leaving the Verifier without an anchor and the AI-drift guard a
no-op. These tests verify user-supplied anchors flow into the constitution and
Project (and that omission still degrades honestly to placeholders).
"""

from __future__ import annotations

from dual_ai_orchestrator.app.autonomous import AutonomousSession
from dual_ai_orchestrator.common.models import ProviderRef


def _bare(**kw) -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s.task = "推进鲁棒多模态动作识别论文"
    s.project_id = "p"
    s.central_question = kw.get("central_question", "")
    s.primary_claim = kw.get("primary_claim", "")
    s.field = kw.get("field", "")
    s.publication_target = kw.get("publication_target", "")
    s._supervisor_ref = ProviderRef(provider="deepseek", model="deepseek-v4")
    s._executor_ref = ProviderRef(provider="kiro", model="claude-sonnet-4.6")
    return s


def test_user_anchors_reach_constitution():
    s = _bare(central_question="per-timestep 证据学习能否提升脏数据鲁棒性？",
              primary_claim="逐帧模态可靠性加权在遮挡下掉点最少且不确定性可校准",
              publication_target="CVPR")
    c = s._default_constitution()
    assert c.central_question == "per-timestep 证据学习能否提升脏数据鲁棒性？"
    assert c.primary_claim.startswith("逐帧模态可靠性加权")
    assert c.publication_target == "CVPR"


def test_user_field_reaches_project():
    s = _bare(field="多模态动作识别 / 鲁棒融合")
    p = s._project()
    assert p.field == "多模态动作识别 / 鲁棒融合"
    assert "鲁棒多模态动作识别" in p.goal  # from task


def test_omitted_anchors_degrade_to_placeholders():
    s = _bare()  # nothing supplied (legacy)
    c = s._default_constitution()
    assert "未指定" in c.central_question
    assert "未指定" in c.primary_claim
    p = s._project()
    assert "未指定" in p.field
    # still a valid, well-formed constitution (firewall projection works)
    assert c.version == 1


def test_constitution_is_well_formed_with_anchors():
    s = _bare(central_question="Q", primary_claim="C", field="F")
    c = s._default_constitution()
    # protected fields are non-empty (R29.4) and the model validates
    assert c.central_question and c.primary_claim
    assert c.claim_policy is not None
