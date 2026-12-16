"""Offline, key-free walkthrough of the autonomous cognitive loop (体验 Demo).

Run it to *experience* AiViber's self-running loop without any API key or
network: it drives the **real** spec engine (Orchestrator + Executor + Supervisor
+ independent Verifier B' + PermissionGate + EscalationGateway) with deterministic
scripted model responses, and narrates each Cycle in plain language so you can
see exactly what the platform decided on your behalf and where it stopped to ask
you.

    python -m dual_ai_orchestrator.examples.autonomous_demo

The scripted storyline is a miniature paper-writing run that exercises every
branch of the loop:

1. 普通工作步（文献综述）——无 claim，直接推进。
2. 带证据的 claim（"方法X在干净划分上仍超基线"）——独立复核 supported → 通过。
3. 证据不足的 claim（"方法X达到SOTA"）——独立复核 insufficient → 判需修正，
   并把修正指令喂给下一轮 Executor（验证→修正闭环）。
4. 修正后的工作步——带上修正指令重跑。
5. 需人工确认的决策（"对外发表论文"）——即便 Supervisor 建议自动通过，确定性 PermissionGate
   也强制升级给人，循环暂停并建 Incident（人在 P3/P4 介入）。

所有"AI"都是确定性脚本，输出每次都一样——这是体验机制，不是真实模型推理。
"""

from __future__ import annotations

import json
import sys


def _force_utf8_stdout() -> None:
    """Make stdout UTF-8 so the demo's box-drawing/emoji render on any console.

    Windows consoles default to a legacy codepage (e.g. GBK) that cannot encode
    '═'/'✅'; reconfigure to UTF-8 with a safe fallback so the demo never crashes
    on output regardless of the active codepage.
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

from dual_ai_orchestrator.cognitive_plane.autonomous_driver import AutonomousCycleDriver
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import EvidenceFirewall
from dual_ai_orchestrator.cognitive_plane.executor import ExecutorRole
from dual_ai_orchestrator.cognitive_plane.orchestrator import Orchestrator
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    VerificationOrchestrator,
)
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    Project,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    Triage,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import EscalationGateway
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


# --- the scripted project + constitution ------------------------------------
def _project() -> Project:
    return Project(
        project_id="demo",
        goal="自动撰写一篇关于跨域动作识别的论文初稿",
        field="机器学习 / 视频理解",
        artifact_type="paper_draft",
        executor_provider=ProviderRef(provider="freemodel", model="gpt-4o-mini"),
        supervisor_provider=ProviderRef(provider="deepseek", model="deepseek-v4"),
    )


def _constitution() -> ProjectConstitution:
    return ProjectConstitution(
        version=1,
        identity="一名需要发表论文的研究者",
        central_question="LLM 的语义知识能否驱动跨域动作识别的迁移？",
        primary_claim="LLM 语义先验可作为跨域迁移的桥梁",
        publication_target="CVPR",
        ethics_policy="不伪造数据、不夸大结论",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.INTERPRETATION),
        priority=["证据充分性", "可复现性"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )


# --- scripted "model" responses ----------------------------------------------
def _action(desc: str) -> str:
    return json.dumps({"narrative": desc, "action": {"description": desc, "kind": "writing"}})


def _action_with_claim(desc: str, statement: str, *, level: ClaimLevel, high_risk: bool) -> str:
    return json.dumps(
        {
            "narrative": desc,
            "action": {"description": desc, "kind": "experiment"},
            "claim": {
                "statement": statement,
                "level": level.value,
                "high_risk": high_risk,
                "evidence": {
                    "raw_evidence_references": ["results/run_42/metrics.json"],
                    "experiment_configs": ["configs/cross_domain.yaml"],
                    "result_hashes": ["a1b2c3"],
                    "statistical_summaries": {"target_acc": 0.78, "baseline_acc": 0.71},
                    "relevant_citations": ["[CLIP, 2021]"],
                    "known_limitations": ["仅在单一目标域验证"],
                    "requested_verdict_schema": {"verdict": "string"},
                },
            },
        }
    )


def _decision(decision_to_make: str) -> str:
    return json.dumps(
        {
            "narrative": "走到一个需要决策的分叉点",
            "decision_request": {
                "current_objective": "完成论文初稿并准备投稿",
                "completed": "正文与实验章节已成稿",
                "decision_to_make": decision_to_make,
                "options": [
                    {"option_id": "A", "description": "现在就对外发表"},
                    {"option_id": "B", "description": "再做一轮内部复核"},
                ],
                "evidence_per_option": {"A": "时间紧", "B": "更稳妥"},
                "cost_and_duration": "A 立即 / B 约 3 天",
                "reversibility": "不可逆：发表后无法撤回",
                "main_uncertainty": "结论是否已足够稳健",
                "recommended_choice": "B",
                "if_postponed": "错过本期 deadline",
            },
        }
    )


def _supervisor(decision: str, triage: Triage) -> str:
    return json.dumps(
        {
            "decision": decision,
            "why": "依据当前证据与项目优先级",
            "missing_evidence": "",
            "required_validation": "",
            "allowed_actions": [decision],
            "forbidden_shortcuts": [],
            "confidence": 0.8,
            "escalate_to_human": triage is Triage.ESCALATE_HUMAN,
            "triage": triage.value,
        }
    )


def _verdict(verdict: str, *, proven: ClaimLevel) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "simpler_explanations": "可能是目标域与源域分布偶然接近",
            "falsification_condition": "在分布差异更大的第三个目标域上重测仍成立",
            "proven_claim_level": proven.value,
        }
    )


_BANNER = "═" * 68


def _print_cycle(c) -> None:
    icon = {
        "PROCEED": "✅ 独立复核通过",
        "CORRECTION": "🔁 独立复核要求修正",
        "ESCALATION": "🛑 独立复核升级人工",
    }.get(c.verifier_disposition or "", "")
    triage = c.triage.value if c.triage else "—"
    line = f"  Cycle {c.seq:>2} [{c.kind:^8}] triage={triage:<14}"
    if c.permission_level:
        line += f" 权限={c.permission_level}"
    print(line)
    print(f"            {c.summary}")
    if icon:
        print(f"            {icon}")
    if c.incident_id:
        print(f"            📋 已建事件单 Incident={c.incident_id}（等你处理）")


def run_demo() -> int:
    _force_utf8_stdout()
    print(_BANNER)
    print("  AiViber 自主认知循环 · 离线体验 Demo（无需任何 API 密钥）")
    print("  模拟执行 → 独立复核 → 等待人工确认")
    print(_BANNER)

    conn = init_db(":memory:")
    orch = Orchestrator(conn, project_id="demo")
    events = EventStore(conn)
    gateway = EscalationGateway(events)

    executor = ExecutorRole(
        FakeProviderAdapter(
            scripted_responses=[
                _action("做文献综述，梳理跨域动作识别相关工作"),
                _action_with_claim(
                    "跑了跨域迁移实验",
                    "方法X在干净数据划分上仍超过基线 7 个点",
                    level=ClaimLevel.INTERPRETATION,
                    high_risk=False,
                ),
                _action_with_claim(
                    "撰写结果章节",
                    "方法X达到了该任务的 SOTA",
                    level=ClaimLevel.MECHANISM_HYPOTHESIS,
                    high_risk=False,
                ),
                _action("根据修正指令补做了第三个目标域的消融实验"),
                _decision("是否现在就把论文对外发表？"),
            ]
        )
    )
    supervisor = SupervisorRole(
        FakeProviderAdapter(
            # 仅决策分叉点会调用 Supervisor；它"建议"自动发表(AUTO_DECIDE)——
            # 但 P4 会被确定性 PermissionGate 强制升级，证明 AI 无法绕过安全边界。
            scripted_responses=[_supervisor("现在就发表", Triage.AUTO_DECIDE)]
        )
    )
    verifier = VerifierRole(
        FakeProviderAdapter(
            scripted_responses=[
                _verdict("supported", proven=ClaimLevel.INTERPRETATION),
                _verdict("insufficient_evidence", proven=ClaimLevel.OBSERVATION),
            ]
        )
    )
    firewall = EvidenceFirewall(ProviderRef(provider="deepseek", model="deepseek-v4"))
    verification = VerificationOrchestrator(
        evidence_firewall=firewall,
        verifier_role=verifier,
        event_store=events,
        project_id="demo",
        escalation_gateway=gateway,
    )
    driver = AutonomousCycleDriver(
        orch,
        executor_role=executor,
        supervisor_role=supervisor,
        escalation_gateway=gateway,
        verification_orchestrator=verification,
    )

    start = orch.start_work_session("demo", iteration_limit=10)
    result = driver.run(start.session, _project(), _constitution(), max_cycles=10)

    print()
    for c in result.cycles:
        _print_cycle(c)
        print()

    print(_BANNER)
    print(f"  跑完 {result.session.completed_cycles} 个 Cycle，状态：{result.session.status}")
    if result.escalated:
        print("  ⏸  循环已暂停，因为走到了一个【必须由你决定】的节点：")
        print(f"     {result.escalation_reason}")
        print("     该示例使用预设响应演示工作流。")
        print("        需要人工确认时，系统记录待处理事项并暂停。")
    else:
        print("  ✅ 本段全部自动推进完成，没有需要你介入的高风险决策。")
    print(_BANNER)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo())
