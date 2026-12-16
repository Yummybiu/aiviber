"""Deterministic system assembly: wire every plane into one entry point (task 23.3).

This module is the *single wiring point* for the dual-plane architecture. It
constructs every control-plane and cognitive-plane component over one shared
SQLite connection and exposes a small, deterministic facade
(:class:`OrchestratorApp`) the CLI / FastAPI control panel call. No component is
left orphaned: every subsystem listed in the design is constructed here and
reachable through the facade, satisfying "no un-integrated code, all components
flow through the entry point" (R5.1 / R21.1 / R22.3 / R16.2 / R33.4).

Design constraints honoured here:

* **Deterministic assembly only.** The assembly layer performs *no* AI semantic
  judgement; it only constructs components and routes calls. The AI roles run
  through injected :class:`ProviderAdapter`s (fake adapters in the MVP / tests),
  never through this layer.
* **MVP "not-doing" actions are force-escalated, never auto-run.** Out-of-MVP
  / direction-changing / irreversible actions (abandon direction, submit paper,
  publish, irreversible delete, top-up budget, modify a protected constitution
  field, agent-spawns-agent, ...) classify as **P3/P4** and are force-escalated
  by the Permission_Gate (R25.8 / R25.9). The assembly never bypasses the gate.
* **The connection is owned by the caller.** Like every persistence component,
  this class neither opens nor closes the connection; it issues no DDL (use
  :func:`dual_ai_orchestrator.persistence.init_db` first).

Security note (network exposure): the optional FastAPI control panel
(:mod:`dual_ai_orchestrator.app.server`) ships **with no authentication** in the
MVP and must be bound to localhost only. The assembly itself exposes no network
surface. See that module's docstring for the explicit risk statement.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from dual_ai_orchestrator.cognitive_plane.claim_guard import ClaimGuard
from dual_ai_orchestrator.cognitive_plane.autonomous_driver import AutonomousCycleDriver
from dual_ai_orchestrator.cognitive_plane.executor import ExecutorRole
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import EvidenceFirewall
from dual_ai_orchestrator.cognitive_plane.hallucination_tracker import (
    HallucinationTracker,
)
from dual_ai_orchestrator.cognitive_plane.orchestrator import Orchestrator
from dual_ai_orchestrator.cognitive_plane.roles import ConfiguredRoles
from dual_ai_orchestrator.cognitive_plane.triage import (
    TriageContext,
    TriageResolution,
    resolve_triage_for_action,
)
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    VerificationOrchestrator,
)
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import (
    Budget,
    Event,
    ProviderRef,
    SupervisorDecision,
    Task,
    TaskState,
)
from dual_ai_orchestrator.common.mvp_metrics import MvpMetric, MvpMetricsCollector
from dual_ai_orchestrator.control_plane.constitution_manager import ConstitutionManager
from dual_ai_orchestrator.control_plane.content_classifier import ContentClassifier
from dual_ai_orchestrator.control_plane.cost_sentinel import CostSentinel
from dual_ai_orchestrator.control_plane.deadlock_detector import DeadlockDetector
from dual_ai_orchestrator.control_plane.degraded_running import DegradedRunningGuard
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationContext,
    EscalationGateway,
    EscalationOutcome,
)
from dual_ai_orchestrator.control_plane.lease_manager import LeaseManager
from dual_ai_orchestrator.control_plane.outbox_dispatcher import OutboxDispatcher
from dual_ai_orchestrator.control_plane.permission_gate import (
    Action,
    ActionKind,
    GateOutcome,
    PermissionGate,
)
from dual_ai_orchestrator.control_plane.human_control import HumanControl
from dual_ai_orchestrator.control_plane.recovery_coordinator import RecoveryCoordinator
from dual_ai_orchestrator.control_plane.runtime_governor import RuntimeGovernor
from dual_ai_orchestrator.persistence.artifact_export import ArtifactExporter
from dual_ai_orchestrator.persistence.artifact_repository import ArtifactRepository
from dual_ai_orchestrator.persistence.checkpoint_store import CheckpointStore
from dual_ai_orchestrator.persistence.constitution_repository import (
    ConstitutionChangeRequestRepository,
    ConstitutionRepository,
    ConstitutionResult,
    ConstitutionService,
)
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.persistence.ledger_projection import (
    LedgerEntry,
    LedgerProjection,
    LedgerType,
)
from dual_ai_orchestrator.persistence.project_repository import (
    ProjectCreateResult,
    ProjectRepository,
    ProjectService,
)
from dual_ai_orchestrator.persistence.run_log import RunLog

__all__ = [
    "AppConfig",
    "OrchestratorApp",
    "build_app",
    "build_sam2_app",
    "WIRED_COMPONENTS",
]

#: Names of every component the assembly wires. Used by
#: :meth:`OrchestratorApp.wired_components` and the no-orphan integration test to
#: assert the full dual-plane surface is reachable through the entry point.
WIRED_COMPONENTS: tuple[str, ...] = (
    # persistence
    "project_service",
    "constitution_service",
    "constitution_change_repo",
    "event_store",
    "ledger",
    "run_log",
    "artifacts",
    "artifact_exporter",
    "checkpoint_store",
    # control plane
    "runtime_governor",
    "lease_manager",
    "cost_sentinel",
    "permission_gate",
    "content_classifier",
    "constitution_manager",
    "escalation_gateway",
    "human_control",
    "outbox_dispatcher",
    "recovery_coordinator",
    "deadlock_detector",
    "degraded_running_guard",
    # cognitive plane
    "orchestrator",
    "evidence_firewall",
    "roles",
    "claim_guard",
    "hallucination_tracker",
    "verifier_role",
    "verification_orchestrator",
    # instrumentation
    "metrics",
)


@dataclass(frozen=True)
class AppConfig:
    """Deterministic configuration for assembling an :class:`OrchestratorApp`."""

    project_id: str
    budget: Budget
    constitution_version: int = 1
    supervisor_provider: ProviderRef | None = None
    verifier_candidates: tuple[ProviderRef, ...] = ()
    confirm_required_points: frozenset[str] = frozenset()


class OrchestratorApp:
    """The single wired entry point over both planes (spec task 23.3).

    Constructs every subsystem over one shared connection and exposes the small
    control-panel surface the CLI / FastAPI panel route to: create project /
    constitution, start / stop / resume a Work_Session, view the Run_Log and the
    four Ledger projections, gate an AI-proposed action (force-escalating P3/P4
    "not-doing" actions), surface an Incident's one-click options, and submit /
    approve a constitution change.

    The caller owns the :class:`sqlite3.Connection`. Assembly is deterministic
    and performs no AI semantic judgement.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        config: AppConfig,
        *,
        roles: ConfiguredRoles | None = None,
        metrics: MvpMetricsCollector | None = None,
    ) -> None:
        self.conn = conn
        self.config = config
        self.project_id = config.project_id
        cv = config.constitution_version

        # --- persistence -------------------------------------------------
        self.project_service = ProjectService(ProjectRepository(conn))
        self.constitution_service = ConstitutionService(ConstitutionRepository(conn))
        self.constitution_change_repo = ConstitutionChangeRequestRepository(conn)
        self.event_store = EventStore(conn)
        self.ledger = LedgerProjection(conn)
        self.run_log = RunLog(conn)
        self.artifacts = ArtifactRepository(conn)
        self.artifact_exporter = ArtifactExporter(self.artifacts)
        self.checkpoint_store = CheckpointStore(conn)

        # --- control plane ----------------------------------------------
        self.runtime_governor = RuntimeGovernor()
        self.lease_manager = LeaseManager(
            conn, self.event_store, project_id=self.project_id, constitution_version=cv
        )
        self.cost_sentinel = CostSentinel(
            conn,
            self.event_store,
            project_id=self.project_id,
            hard_budget=config.budget.hard_budget,
            budget=config.budget,
            constitution_version=cv,
        )
        self.permission_gate = PermissionGate(
            self.event_store, cost_sentinel=self.cost_sentinel, constitution_version=cv
        )
        self.content_classifier = ContentClassifier()
        self.constitution_manager = ConstitutionManager(
            self.event_store,
            self.constitution_change_repo,
            self.constitution_service,
        )
        self.escalation_gateway = EscalationGateway(self.event_store, ledger=self.ledger)
        self.human_control = HumanControl(
            conn, confirm_required_points=set(config.confirm_required_points)
        )
        # Non-idempotent side-effect outbox + crash-recovery coordination
        # (R26 three-phase outbox / R24.6 resume without repeating effects).
        self.outbox_dispatcher = OutboxDispatcher(
            conn,
            self.event_store,
            project_id=self.project_id,
            constitution_version=cv,
        )
        self.recovery_coordinator = RecoveryCoordinator(
            self.checkpoint_store, self.outbox_dispatcher
        )
        # Cognitive-deadlock detection routes its escalations through the same
        # deduplicating gateway (R18).
        self.deadlock_detector = DeadlockDetector(
            self.event_store, gateway=self.escalation_gateway
        )
        # Degraded-running safety constraints reuse the canonical Run_Log (R14).
        self.degraded_running_guard = DegradedRunningGuard(self.run_log)

        # --- cognitive plane --------------------------------------------
        self.roles = roles
        self.orchestrator = Orchestrator(
            conn,
            project_id=self.project_id,
            constitution_version=cv,
            human_control=self.human_control,
        )
        supervisor_provider = config.supervisor_provider
        self.evidence_firewall: EvidenceFirewall | None = (
            EvidenceFirewall(
                supervisor_provider,
                verifier_candidates=config.verifier_candidates,
            )
            if supervisor_provider is not None
            else None
        )

        # claim-strength guardrail + Claim_Drift detection (R9.5 / R10.4) and the
        # Hallucination_Flag lifecycle tracker (R10) - both deterministic glue.
        self.claim_guard = ClaimGuard()
        self.hallucination_tracker = HallucinationTracker(
            event_store=self.event_store,
            run_log=self.run_log,
            project_id=self.project_id,
            constitution_version=cv,
        )
        # The Verifier role wrapper + the review-before-advance orchestrator are
        # wired only when both an Evidence_Firewall and a configured Verifier
        # backend exist (R1.9 leaves the Verifier on the Supervisor backend); the
        # keys stay present in ``wired_components`` either way so the full surface
        # is introspectable.
        self.verifier_role: VerifierRole | None = (
            VerifierRole(roles.verifier_adapter) if roles is not None else None
        )
        self.verification_orchestrator: VerificationOrchestrator | None = (
            VerificationOrchestrator(
                evidence_firewall=self.evidence_firewall,
                verifier_role=self.verifier_role,
                event_store=self.event_store,
                project_id=self.project_id,
                constitution_version=cv,
                escalation_gateway=self.escalation_gateway,
                claim_guard=self.claim_guard,
            )
            if self.evidence_firewall is not None and self.verifier_role is not None
            else None
        )

        # --- instrumentation --------------------------------------------
        self.metrics = metrics or MvpMetricsCollector()

    # ------------------------------------------------------------------
    # wiring introspection (no-orphan guarantee, R5.1)
    # ------------------------------------------------------------------
    def wired_components(self) -> dict[str, object]:
        """Return every wired component keyed by name (proves no orphan code).

        ``evidence_firewall`` / ``verifier_role`` / ``verification_orchestrator``
        may be ``None`` when no Supervisor Provider or role bindings are
        configured (R1.9 leaves the Verifier on the Supervisor backend); they are
        still present as keys so the full dual-plane surface is introspectable.
        """
        return {name: getattr(self, name) for name in WIRED_COMPONENTS}

    # ------------------------------------------------------------------
    # project / constitution (R1 / R2 / R29)
    # ------------------------------------------------------------------
    def create_project(self, **kwargs: Any) -> ProjectCreateResult:
        """Create + validate a Project (R1). Delegates to :class:`ProjectService`."""
        return self.project_service.create_project(**kwargs)

    def create_constitution(self, **kwargs: Any) -> ConstitutionResult:
        """Create the version-1 Project_Constitution (R2/R29.1)."""
        return self.constitution_service.create_constitution(self.project_id, **kwargs)

    def submit_constitution_change(self, ccr: Any, *, within_threshold: bool = False):
        """Submit a constitution Change_Request; protected fields force-escalate (R29)."""
        return self.constitution_manager.submit_change_request(
            ccr, within_threshold=within_threshold
        )

    def approve_constitution_change(self, ccr_id: str, approver: Any, *, approved: bool = True):
        """Apply a Human approval / rejection to a pending change (R29.4/R29.7).

        An AI actor can never approve a protected-field change (enforced in the
        :class:`ConstitutionManager`).
        """
        return self.constitution_manager.attempt_approval(
            ccr_id, approver, approved=approved
        )

    # ------------------------------------------------------------------
    # Work_Session lifecycle (R5 / R21)
    # ------------------------------------------------------------------
    def start_work_session(self, **kwargs: Any):
        """Start a Work_Session with the Executor active, or reject (R5.1/R5.8)."""
        return self.orchestrator.start_work_session(**kwargs)

    def stop_work_session(self, session_id: str):
        """Cooperatively stop a running session at the Cycle boundary (R21.1/R21.2)."""
        return self.human_control.stop(session_id)

    def resume_work_session(self, session_id: str):
        """Resume a paused session from its pause point (R21.6/R21.7/R24.6)."""
        return self.human_control.resume(session_id)

    # ------------------------------------------------------------------
    # observability (R22 / R33.4)
    # ------------------------------------------------------------------
    def view_run_log(self, session_id: str, **filters: Any) -> list[dict]:
        """View the Run_Log time-series for a session (R22.5)."""
        return self.run_log.query(session_id=session_id, **filters)

    def view_ledgers(self) -> dict[LedgerType, list[LedgerEntry]]:
        """Project all four read-only Ledgers for the project (R33.4)."""
        return {
            ledger: self.ledger.project(ledger, project_id=self.project_id)
            for ledger in LedgerType
        }

    def view_ledger(self, ledger_type: LedgerType, **filters: Any) -> list[LedgerEntry]:
        """Project a single Ledger for the project (R33.4)."""
        return self.ledger.project(ledger_type, project_id=self.project_id, **filters)

    # ------------------------------------------------------------------
    # permission gate (R31 / R25.8 / R25.9)
    # ------------------------------------------------------------------
    def gate_action(
        self, action: Action, *, task: Any = None, now: datetime | None = None
    ) -> GateOutcome:
        """Run an AI-proposed action through the Permission_Gate (R31.1/R31.9).

        P3/P4 (and the unconditional-escalation set) are force-escalated and
        never auto-executed - this is how every MVP "not-doing" action is kept
        out of autonomous execution (R25.8/R25.9). AI suggestions cannot override
        the verdict.
        """
        return self.permission_gate.gate(action, task=task, now=now)

    def gate_not_doing_action(
        self, kind: ActionKind, *, action_id: str | None = None, task_id: str | None = None
    ) -> GateOutcome:
        """Build + gate a representative MVP "not-doing" action (R25.8/R25.9).

        Convenience for the control panel: constructs a minimal :class:`Action`
        for ``kind`` and gates it. P3/P4 kinds force-escalate.
        """
        action = Action(
            action_id=action_id or f"act-{kind.value.lower()}",
            project_id=self.project_id,
            kind=kind,
            description=f"control-panel proposed action: {kind.value}",
            task_id=task_id,
        )
        return self.gate_action(action)

    # ------------------------------------------------------------------
    # escalation / incident (R16 / R8)
    # ------------------------------------------------------------------
    def escalate(self, ctx: EscalationContext) -> EscalationOutcome:
        """Route an escalation trigger through the deduplicating gateway (R8.8/R16)."""
        return self.escalation_gateway.escalate_deduplicated(ctx)

    def incident_options(self, outcome: EscalationOutcome) -> list[str]:
        """Return the four one-click options for an Incident (R16.2/R25.4)."""
        return self.escalation_gateway.notify_human(outcome.incident_package)

    def resolve_incident(self, incident_id: str, **kwargs: Any) -> Event:
        """Mark an Incident resolved so the same key may escalate again (R16.7)."""
        return self.escalation_gateway.resolve_incident(incident_id, **kwargs)

    # ------------------------------------------------------------------
    # triage (cognitive advice + deterministic hard guardrail, R7/R8)
    # ------------------------------------------------------------------
    def resolve_triage(
        self,
        supervisor_decision: SupervisorDecision,
        action: Action,
        *,
        context: TriageContext | None = None,
        task: Task | None = None,
        now: datetime | None = None,
    ) -> TriageResolution:
        """Resolve a Decision_Request's Triage through both layers (R7.2/R8.1-8.6).

        Layer 1 is the deterministic Permission_Gate hard guardrail (P3/P4 force
        escalation, non-convergence, ambiguous outcome) which the AI cannot
        override; layer 2 adopts the Supervisor's suggestion. Reuses the wired
        :class:`PermissionGate`.
        """
        return resolve_triage_for_action(
            supervisor_decision,
            gate=self.permission_gate,
            action=action,
            context=context,
            task=task,
            now=now,
        )

    # ------------------------------------------------------------------
    # crash recovery (R24.6 / R15.4 / R26.7)
    # ------------------------------------------------------------------
    def recover(self, session_id: str, **kwargs: Any) -> Any:
        """Plan a safe resume after a crash (no repeated Cycles/side effects).

        Delegates to the wired :class:`RecoveryCoordinator`, which resumes from
        the next Cycle and probes unreconciled outbox records rather than blindly
        replaying them (ambiguous outcomes pause + escalate; R26.7).
        """
        return self.recovery_coordinator.recover(session_id, **kwargs)

    # ------------------------------------------------------------------
    # autonomous self-running loop (closes the 0→1→100 paper loop)
    # ------------------------------------------------------------------
    def build_autonomous_driver(self) -> AutonomousCycleDriver | None:
        """Wire the Executor + Supervisor roles into a self-running cycle driver.

        Returns ``None`` when no role bindings are configured (``roles`` is
        ``None``); otherwise returns an :class:`AutonomousCycleDriver` over the
        wired :class:`Orchestrator` that drives the work→supervise→decide loop
        autonomously (P0/P1/P2 auto-decided, P3/P4 force-escalated). Budget
        enforcement for cost-bearing actions remains the Executor's
        execution-time concern (budget_guard / CostSentinel).
        """
        if self.roles is None:
            return None
        return AutonomousCycleDriver(
            self.orchestrator,
            executor_role=ExecutorRole(self.roles.executor_adapter),
            supervisor_role=SupervisorRole(self.roles.supervisor_adapter),
            escalation_gateway=self.escalation_gateway,
            verification_orchestrator=self.verification_orchestrator,
        )

    # ------------------------------------------------------------------
    # MVP metrics (R25.10)
    # ------------------------------------------------------------------
    def refresh_metrics_from_events(self) -> dict[MvpMetric, Any]:
        """Fold the project's full event stream into the metrics collector.

        Pure data-collection instrumentation (R25.10): derives only the
        mechanically-unambiguous indicators and never makes a product-level
        human-review judgement (R25.7). Returns the resulting snapshot.
        """
        events = self.event_store.query(project_id=self.project_id)
        self.metrics.instrument_from_events(events)
        return self.metrics.snapshot()

    def metrics_snapshot(self) -> dict[MvpMetric, Any]:
        """Return the current MVP metric snapshot without re-folding events."""
        return self.metrics.snapshot()


# ----------------------------------------------------------------------
# builders
# ----------------------------------------------------------------------
def build_app(
    conn: sqlite3.Connection,
    config: AppConfig,
    *,
    roles: ConfiguredRoles | None = None,
    metrics: MvpMetricsCollector | None = None,
) -> OrchestratorApp:
    """Assemble an :class:`OrchestratorApp` over an initialized connection.

    The connection must already have the schema applied (use
    :func:`dual_ai_orchestrator.persistence.init_db`). Deterministic and
    dependency-free.
    """
    return OrchestratorApp(conn, config, roles=roles, metrics=metrics)


def build_sam2_app(
    conn: sqlite3.Connection,
    *,
    persist: bool = True,
    metrics: MvpMetricsCollector | None = None,
):
    """Assemble a runnable MVP instance for the SAM2 scenario fixture (task 23.1+23.3).

    Wires :func:`dual_ai_orchestrator.examples.sam2_scenario.build_sam2_scenario`
    through the canonical services on ``conn``. When ``persist`` is true (the
    default) the Project + version-1 Constitution are created via the real
    :class:`ProjectService` / :class:`ConstitutionService`, so the whole MVP loop
    runs end to end against a fake-adapter backend with the GPU-occupied /
    non-GPU-only invariant in force.

    Returns ``(app, scenario)``.
    """
    # Imported lazily to avoid a hard dependency cycle (examples -> app -> examples).
    from dual_ai_orchestrator.examples.sam2_scenario import (
        build_sam2_roles,
        build_sam2_scenario,
    )

    scenario = build_sam2_scenario()
    config = AppConfig(
        project_id=scenario.project_id,
        budget=scenario.budget,
        constitution_version=1,
        supervisor_provider=scenario.supervisor_provider,
    )
    app = build_app(conn, config, roles=build_sam2_roles(), metrics=metrics)

    if persist:
        project_result = app.create_project(**scenario.project_kwargs())
        if not project_result.ok:
            raise RuntimeError(
                f"SAM2 project creation failed: {project_result.errors}"
            )
        constitution_result = app.create_constitution(**scenario.constitution_kwargs())
        if not constitution_result.ok:
            raise RuntimeError(
                f"SAM2 constitution creation failed: {constitution_result.errors}"
            )

    return app, scenario
