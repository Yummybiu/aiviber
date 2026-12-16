"""Autonomous cognitive cycle driver — closes the self-running paper loop.

This is the missing production wiring that turns the deterministic
:class:`~dual_ai_orchestrator.cognitive_plane.orchestrator.Orchestrator` loop
into a *self-running* work-supervise-decide cycle. The Orchestrator deliberately
stays AI-free and drives Cycles through an injected ``cycle_step`` callable; in
tests that callable is a scripted fake. This module provides the **real**
``cycle_step`` that wires the three spec AI roles together so the platform can
advance a paper from 0→1 and 1→100 with the human only on the loop:

    Executor.advance()                      # 推进项目；在分叉点产出 Decision_Request
        │  (fork → Decision_Request)
        ▼
    Orchestrator.submit_decision_request()  # 校验 R6.1 字段 + 记 Decision_Ledger
        ▼
    Supervisor.decide()                     # 产出结构化 Supervisor_Decision (AI 建议)
        ▼
    resolve_triage_for_action(PermissionGate)  # 两层裁决：确定性硬护栏覆盖 AI 建议
        ▼
    Orchestrator.apply_supervisor_decision() # AUTO_DECIDE→下达 Directive 续跑；
                                             # REQUEST_EVIDENCE→要证据；ESCALATE_HUMAN→升级暂停

第一原则在此处体现：**控制平面（PermissionGate）的裁决覆盖 AI 的 triage 建议**。
即使 Supervisor 把一个 P3/P4 动作建议为 AUTO_DECIDE，``resolve_triage_for_action``
也会强制 ESCALATE_HUMAN，driver 据此暂停并升级，AI 无法绕过。

driver 本身不直接写事件流 / Run_Log（除经由 Orchestrator 的规范方法）；它产出
:class:`CycleStep`，由 :meth:`Orchestrator.complete_cycle` 原子落盘 + 检查点。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from dual_ai_orchestrator.cognitive_plane.action_classifier import classify_action_kind
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import (
    ClaimRisk,
    ClaimUnderReview,
    EvidenceFirewallError,
)
from dual_ai_orchestrator.cognitive_plane.executor import (
    ExecutorConstraintError,
    ExecutorRole,
)
from dual_ai_orchestrator.cognitive_plane.orchestrator import (
    CycleStep,
    Orchestrator,
)
from dual_ai_orchestrator.cognitive_plane.roles import RoleOutputError
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.cognitive_plane.triage import (
    TriageContext,
    resolve_triage,
)
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    VerificationOrchestrator,
)
from dual_ai_orchestrator.common.models import (
    CheckpointRef,
    ControlPlaneVerdict,
    Project,
    ProjectConstitution,
    SupervisorDecision,
    Triage,
    WorkSession,
)
from dual_ai_orchestrator.control_plane.permission_gate import (
    Action,
    PermissionLevel,
    classify_permission_level,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationCategory,
    EscalationContext,
    EscalationGateway,
    IncidentOptionSet,
)

__all__ = ["CycleReport", "AutonomousRunResult", "AutonomousCycleDriver"]

#: 权限级别 → 升级类别（driver 升级时构造 EscalationContext）。
_LEVEL_TO_CATEGORY: dict[PermissionLevel, EscalationCategory] = {
    PermissionLevel.P4: EscalationCategory.PERMISSION_P4_IRREVERSIBLE,
    PermissionLevel.P3: EscalationCategory.PERMISSION_P3_DIRECTION,
}


@dataclass(frozen=True, slots=True)
class CycleReport:
    """A human-readable record of what one autonomous Cycle did."""

    seq: int
    kind: str  # "action" | "decision"
    triage: Triage | None
    summary: str
    escalated: bool = False
    permission_level: str | None = None
    incident_id: str | None = None
    #: For an action that carried a claim, the Verifier disposition
    #: ("PROCEED" | "CORRECTION" | "ESCALATION"); ``None`` when no claim reviewed.
    verifier_disposition: str | None = None


@dataclass
class AutonomousRunResult:
    """Outcome of an autonomous run (a bounded sequence of Cycles)."""

    session: WorkSession
    cycles: list[CycleReport] = field(default_factory=list)
    escalated: bool = False
    escalation_reason: str | None = None
    incident_id: str | None = None
    stopped_reason: str | None = None


class AutonomousCycleDriver:
    """Wires Executor → Supervisor → PermissionGate → Orchestrator into a cycle_step.

    Parameters
    ----------
    orchestrator:
        The deterministic Work_Session loop driver (validation + ledger + Run_Log
        + checkpoints). The driver calls its ``submit_decision_request`` /
        ``apply_supervisor_decision`` for the canonical decision-ledger writes and
        ``run_cycles`` to sequence Cycles.
    executor_role / supervisor_role:
        The two cognitive roles (run on injected Provider adapters; fakes in
        tests). The Verifier is reached separately by the
        VerificationOrchestrator and is out of this minimal loop's scope.

    Notes
    -----
    Permission classification at the decision-routing stage uses the **pure**
    :func:`classify_permission_level` (no budget side-effects): the gate verdict
    fed to :func:`resolve_triage` is ``FORCE_ESCALATION`` for P3/P4 and
    ``ALLOW_EXECUTION`` otherwise. Actual budget reservation for a cost-bearing
    (P2) action is a *execution-time* concern handled by the Executor's
    ``budget_guard`` / CostSentinel, not by decision routing — keeping the
    decision loop free of premature reservations.
    """

    def __init__(
        self,
        orchestrator: Orchestrator,
        *,
        executor_role: ExecutorRole,
        supervisor_role: SupervisorRole,
        escalation_gateway: EscalationGateway | None = None,
        verification_orchestrator: VerificationOrchestrator | None = None,
    ) -> None:
        self._orch = orchestrator
        self._executor = executor_role
        self._supervisor = supervisor_role
        self._gateway = escalation_gateway
        self._verifier = verification_orchestrator
        self._escalated = False
        self._escalation_reason: str | None = None
        self._incident_id: str | None = None
        self._reports: list[CycleReport] = []
        #: A Verifier correction directive produced in the previous Cycle, fed to
        #: the next Executor.advance so it revises before continuing (R9.4 loop).
        self._pending_directive: str = ""

    # ------------------------------------------------------------------
    def make_cycle_step(
        self,
        project: Project,
        constitution: ProjectConstitution,
        *,
        now: datetime | None = None,
    ):
        """Return a ``cycle_step(session, seq) -> CycleStep`` closure for run_cycles."""

        def cycle_step(session: WorkSession, seq: int) -> CycleStep:
            return self._run_one(project, constitution, seq, now=now)

        return cycle_step

    def run(
        self,
        session: WorkSession,
        project: Project,
        constitution: ProjectConstitution,
        *,
        max_cycles: int | None = None,
        now: datetime | None = None,
    ) -> AutonomousRunResult:
        """Run autonomous Cycles until iteration limit / escalation / stop.

        Reuses :meth:`Orchestrator.run_cycles`; escalation pauses the loop at the
        next Cycle boundary via the ``stop_requested`` hook (the escalating Cycle
        itself still records its decision).
        """
        self._escalated = False
        self._escalation_reason = None
        self._incident_id = None
        self._reports = []
        self._pending_directive = ""
        final = self._orch.run_cycles(
            session,
            self.make_cycle_step(project, constitution, now=now),
            stop_requested=lambda: self._escalated,
            max_cycles=max_cycles,
        )
        return AutonomousRunResult(
            session=final,
            cycles=list(self._reports),
            escalated=self._escalated,
            escalation_reason=self._escalation_reason,
            incident_id=self._incident_id,
            stopped_reason="escalated" if self._escalated else None,
        )

    # ------------------------------------------------------------------
    def _run_one(
        self,
        project: Project,
        constitution: ProjectConstitution,
        seq: int,
        *,
        now: datetime | None,
    ) -> CycleStep:
        # --- Executor advances the project one step --------------------------
        # Consume any pending Verifier correction directive from the prior Cycle
        # so the Executor revises this step before continuing (R9.4 loop).
        directive = self._pending_directive
        self._pending_directive = ""
        try:
            output = self._executor.advance(project, constitution, directive=directive)
        except (ExecutorConstraintError, RoleOutputError) as exc:
            # Budget/sandbox/resource violation or malformed output → escalate.
            self._escalated = True
            self._escalation_reason = f"executor_constraint: {exc}"
            report = CycleReport(
                seq=seq, kind="action", triage=None,
                summary=f"Executor 受阻并升级：{exc}", escalated=True,
            )
            self._reports.append(report)
            return CycleStep(run_log_note=report.summary)

        # --- Non-fork action: independently verify any claim, then record ----
        if not output.needs_decision:
            note = output.narrative or (
                output.action.description if output.action else "(executor step)"
            )
            # If this step asserted a load-bearing claim, route it through the
            # independent, memoryless Verifier (B') BEFORE accepting the step
            # (R5.5 / R9.1; 防共同幻觉与 claim 漂移). No claim, or no verifier
            # wired → behave exactly as before.
            if output.claim is not None and self._verifier is not None:
                return self._verify_claim(project, constitution, seq, output, note, now=now)
            self._reports.append(
                CycleReport(seq=seq, kind="action", triage=None, summary=note)
            )
            return CycleStep(run_log_note=note)

        # --- Fork: route the Decision_Request through the decision pipeline ---
        dr = output.decision_request
        # Canonical validation + Decision_Ledger DECISION_REQUESTED (no session_id:
        # the Run_Log entry is written once by complete_cycle from the CycleStep).
        submit = self._orch.submit_decision_request(dr, task_id=f"cycle-{seq}")
        if not submit.accepted:
            # Malformed request (should not happen — Pydantic already validated),
            # surface as escalation rather than silently dropping.
            self._escalated = True
            self._escalation_reason = f"invalid_decision_request: {submit.message}"
            report = CycleReport(
                seq=seq, kind="decision", triage=None,
                summary=submit.message, escalated=True,
            )
            self._reports.append(report)
            return CycleStep(decision_request=dr, run_log_note=submit.message)

        # Supervisor (AI) produces a structured suggestion.
        sd = self._supervisor.decide(dr, project, constitution)

        # Two-layer triage (first principle): the deterministic permission level
        # overrides the AI's triage suggestion. Pure classification — no budget
        # side-effects at decision time (P2 reservation is an execution concern).
        action = Action(
            action_id=f"cycle-{seq}",
            project_id=project.project_id,
            kind=classify_action_kind(dr.decision_to_make),
            description=dr.decision_to_make,
        )
        level = classify_permission_level(action)
        gate_verdict = (
            ControlPlaneVerdict.FORCE_ESCALATION
            if level in (PermissionLevel.P3, PermissionLevel.P4)
            else ControlPlaneVerdict.ALLOW_EXECUTION
        )
        final_triage = resolve_triage(
            sd, gate_verdict=gate_verdict, context=TriageContext()
        )

        # Bind the control-plane-resolved triage onto the decision actually applied
        # (first principle: the gate verdict wins over the AI's suggestion).
        sd_final: SupervisorDecision = (
            sd
            if sd.triage is final_triage
            else sd.model_copy(
                update={
                    "triage": final_triage,
                    "escalate_to_human": final_triage is Triage.ESCALATE_HUMAN,
                }
            )
        )
        apply = self._orch.apply_supervisor_decision(sd_final, task_id=f"cycle-{seq}")

        level_str = level.value
        if final_triage is Triage.ESCALATE_HUMAN:
            self._escalated = True
            self._escalation_reason = (
                f"triage=ESCALATE_HUMAN (permission {level_str}) on: {dr.decision_to_make}"
            )
            incident_id = self._create_incident(project, seq, level, dr.decision_to_make)
            summary = f"升级人工（{level_str}）：{dr.decision_to_make}"
            self._reports.append(
                CycleReport(
                    seq=seq, kind="decision", triage=final_triage, summary=summary,
                    escalated=True, permission_level=level_str, incident_id=incident_id,
                )
            )
            return CycleStep(
                decision_request=dr, supervisor_decision=sd_final, run_log_note=summary,
            )
        elif final_triage is Triage.REQUEST_EVIDENCE:
            summary = f"需补证据：{sd_final.missing_evidence or dr.decision_to_make}"
        else:  # AUTO_DECIDE
            summary = f"自动决策（{level_str}）：{sd_final.decision}"

        self._reports.append(
            CycleReport(
                seq=seq,
                kind="decision",
                triage=final_triage,
                summary=summary,
                escalated=False,
                permission_level=level_str,
            )
        )
        return CycleStep(
            decision_request=dr,
            supervisor_decision=sd_final,
            run_log_note=summary,
        )

    def _verify_claim(
        self,
        project: Project,
        constitution: ProjectConstitution,
        seq: int,
        output,
        note: str,
        *,
        now: datetime | None,
    ) -> CycleStep:
        """Route an Executor claim through the independent Verifier (R5.5/R9.1).

        The claim is reviewed by the memoryless, evidence-firewalled Verifier (B')
        — cross-model-family for high-risk claims (R30.5) — *before* the action is
        accepted. Disposition:

        * ``PROCEED``      → claim supported; record the action and continue.
        * ``CORRECTION``   → record as needs-revision (the loop will revise next).
        * ``ESCALATION``   → contradicted / high-risk problem → pause + Incident,
          surfaced through the same channel as P3/P4 escalations and the MCP
          bridge (one place for the human to resolve).

        If the Evidence Firewall refuses to build a safe package (R30.6), the
        review is not started and the claim is escalated (fail-safe) rather than
        silently accepted.
        """
        claim = output.claim
        claim_under_review = ClaimUnderReview(
            claim_under_review=claim.statement,
            claim_level=claim.level,
            risk=ClaimRisk.HIGH if claim.high_risk else ClaimRisk.LOW,
        )
        stage_id = f"cycle-{seq}"
        try:
            outcome = self._verifier.verify_stage(
                stage_id=stage_id,
                claim=claim_under_review,
                evidence=claim.evidence,
                constitution=constitution,
                task_id=stage_id,
                escalation_context=self._build_claim_escalation_context(
                    project, seq, claim.statement
                ),
            )
        except EvidenceFirewallError as exc:
            # R30.6: cannot build a safe Verifier_Package → refuse review, escalate.
            self._escalated = True
            self._escalation_reason = f"evidence_firewall_refused: {exc}"
            incident_id = self._create_incident(
                project, seq, PermissionLevel.P3, f"claim 复核无法安全启动：{claim.statement}"
            )
            summary = f"证据防火墙拒绝复核（升级）：{exc.reason if hasattr(exc, 'reason') else exc}"
            self._reports.append(
                CycleReport(
                    seq=seq, kind="action", triage=Triage.ESCALATE_HUMAN, summary=summary,
                    escalated=True, permission_level="P3", incident_id=incident_id,
                    verifier_disposition="ESCALATION",
                )
            )
            return CycleStep(run_log_note=summary)

        disposition = outcome.disposition
        if disposition == "ESCALATION":
            self._escalated = True
            self._escalation_reason = (
                f"verifier_escalation (verdict={outcome.verdict.verdict}) on claim: "
                f"{claim.statement}"
            )
            self._incident_id = (
                outcome.escalation.incident_id if outcome.escalation is not None else None
            )
            summary = (
                f"独立复核升级（{outcome.verdict.verdict}）：{claim.statement}"
            )
            self._reports.append(
                CycleReport(
                    seq=seq, kind="action", triage=Triage.ESCALATE_HUMAN, summary=summary,
                    escalated=True, incident_id=self._incident_id,
                    verifier_disposition="ESCALATION",
                )
            )
            return CycleStep(run_log_note=summary)

        if disposition == "CORRECTION":
            # Carry the Verifier's correction directive into the next Cycle so the
            # Executor revises before continuing (R9.4 verify→revise loop).
            self._pending_directive = outcome.correction_directive or (
                f"独立复核判定 '{outcome.verdict.verdict}'，请补强证据后重述该 claim：{claim.statement}"
            )
            summary = f"独立复核需修正（{outcome.verdict.verdict}）：{note}"
            self._reports.append(
                CycleReport(
                    seq=seq, kind="action", triage=Triage.REQUEST_EVIDENCE, summary=summary,
                    verifier_disposition="CORRECTION",
                )
            )
            return CycleStep(run_log_note=summary)

        # PROCEED: claim supported by the independent review.
        summary = f"独立复核通过：{note}"
        self._reports.append(
            CycleReport(
                seq=seq, kind="action", triage=None, summary=summary,
                verifier_disposition="PROCEED",
            )
        )
        return CycleStep(run_log_note=summary)

    def _build_claim_escalation_context(
        self, project: Project, seq: int, claim_statement: str
    ) -> EscalationContext:
        """Build the dedup escalation context for a Verifier-escalated claim."""
        return EscalationContext(
            project_id=project.project_id,
            task_id=f"cycle-{seq}",
            failure_category="verifier_escalation",
            what_happened=f"独立复核(B')判定该 claim 需人工关注：{claim_statement}",
            what_completed=f"已完成 {seq} 个 Cycle",
            irreversible_occurred=False,
            system_status="paused_awaiting_human",
            suggested_human_action=f"请复核该被独立复核质疑的 claim：{claim_statement}",
            safe_resume_point=CheckpointRef(
                checkpoint_id=f"auto-cycle-{seq}",
                session_id=f"auto-{project.project_id}",
                cycle_seq=seq,
            ),
            option_set=IncidentOptionSet.MVP,
            escalation_category=EscalationCategory.CLAIM_INTEGRITY,
            cause_signature=f"verifier:{claim_statement[:120]}",
        )

    def _create_incident(
        self,
        project: Project,
        seq: int,
        level: PermissionLevel,
        decision_to_make: str,
    ) -> str | None:
        """Create a deduplicated Incident for an escalated decision (if a gateway is wired).

        Routes through :meth:`EscalationGateway.escalate_deduplicated` so the
        escalation surfaces in ``list_pending_incidents`` and can be closed with
        ``resolve_incident`` — the same channel the MCP bridge exposes, giving
        the human one place to resolve every escalation.
        """
        if self._gateway is None:
            return None
        category = _LEVEL_TO_CATEGORY.get(level, EscalationCategory.PERMISSION_P3_DIRECTION)
        ctx = EscalationContext(
            project_id=project.project_id,
            task_id=f"cycle-{seq}",
            failure_category=f"permission_{level.value}",
            what_happened=f"自主循环走到需人工确认的决策：{decision_to_make}",
            what_completed=f"已完成 {seq} 个 Cycle",
            irreversible_occurred=level is PermissionLevel.P4,
            system_status="paused_awaiting_human",
            suggested_human_action=f"请确认是否执行该 {level.value} 级决策：{decision_to_make}",
            safe_resume_point=CheckpointRef(
                checkpoint_id=f"auto-cycle-{seq}",
                session_id=f"auto-{project.project_id}",
                cycle_seq=seq,
            ),
            option_set=IncidentOptionSet.MVP,
            escalation_category=category,
            cause_signature=f"{level.value}:{decision_to_make[:120]}",
        )
        outcome = self._gateway.escalate_deduplicated(ctx)
        self._incident_id = outcome.incident_id
        return outcome.incident_id
