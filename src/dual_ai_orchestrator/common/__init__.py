"""Shared utilities and core domain contracts for the orchestrator.

Exposes:

* :mod:`dual_ai_orchestrator.common.testing` - common Hypothesis presets.
* :mod:`dual_ai_orchestrator.common.deterministic` - deterministic stub that
  replaces AI semantic judgment in property tests.
* :mod:`dual_ai_orchestrator.common.models` - core Pydantic v2 domain types and
  enums (spec task 1.2), importable by every plane.
"""

from dual_ai_orchestrator.common.deterministic import DeterministicJudgmentStub
from dual_ai_orchestrator.common.models import (
    PROTECTED_CONSTITUTION_FIELDS,
    ActorRef,
    Artifact,
    Budget,
    BudgetReservation,
    CheckpointRef,
    ClaimLevel,
    ClaimPolicy,
    ConstitutionChangeRequest,
    ContentType,
    ControlPlaneVerdict,
    Cycle,
    DecisionRequest,
    Event,
    EventType,
    FaultSeverity,
    HallucinationFlag,
    IncidentPackage,
    Lease,
    Option,
    PermissionLevel,
    PermissionVerdict,
    Project,
    ProjectConstitution,
    ProviderRef,
    ResourceConstraint,
    SideEffectClass,
    SideEffectLevel,
    SupervisorDecision,
    Task,
    TaskState,
    Triage,
    VerifierPackage,
    VerifierVerdict,
    WorkSession,
)
from dual_ai_orchestrator.common.mvp_metrics import (
    HUMAN_JUDGEMENT_METRICS,
    MetricKind,
    MetricValue,
    MvpMetric,
    MvpMetricsCollector,
)
from dual_ai_orchestrator.common.testing import COMMON_SETTINGS, CRITICAL_SETTINGS

__all__ = [
    # testing helpers
    "DeterministicJudgmentStub",
    "COMMON_SETTINGS",
    "CRITICAL_SETTINGS",
    # MVP metric data-collection instrumentation (task 23.1)
    "MvpMetric",
    "MetricKind",
    "MetricValue",
    "MvpMetricsCollector",
    "HUMAN_JUDGEMENT_METRICS",
    # enums
    "Triage",
    "ClaimLevel",
    "SideEffectClass",
    "SideEffectLevel",
    "TaskState",
    "PermissionLevel",
    "ContentType",
    "EventType",
    "ControlPlaneVerdict",
    "FaultSeverity",
    # supporting value objects
    "ProviderRef",
    "ActorRef",
    "Option",
    "ClaimPolicy",
    "ResourceConstraint",
    "CheckpointRef",
    "Artifact",
    "Cycle",
    # core domain models
    "Project",
    "ProjectConstitution",
    "PROTECTED_CONSTITUTION_FIELDS",
    "ConstitutionChangeRequest",
    "WorkSession",
    "DecisionRequest",
    "SupervisorDecision",
    "VerifierPackage",
    "VerifierVerdict",
    "Task",
    "Lease",
    "BudgetReservation",
    "PermissionVerdict",
    "Event",
    "HallucinationFlag",
    "IncidentPackage",
    "Budget",
]
