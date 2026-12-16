"""Cognitive Plane (AI).

Three logical roles - Executor (A), Supervisor / Synthetic PI (B) and
Verifier (B') - coordinated by the Orchestrator through the work -> supervise ->
verify loop. The concrete role wrappers (spec tasks 12.1-12.4) and the Evidence
Firewall (spec task 13.1) live here; the Orchestrator is added by later tasks.
"""

# --- Evidence Firewall: Verifier_Package whitelist projection (spec task 13.1)
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import (
    EVIDENCE_SOURCED_WHITELIST_FIELDS,
    NARRATIVE_BLOCKLIST_FIELDS,
    VERIFIER_PACKAGE_WHITELIST_FIELDS,
    ClaimRisk,
    ClaimUnderReview,
    EvidenceFirewall,
    EvidenceFirewallError,
    is_cross_family,
    model_family,
)

# --- Three-role prompt config + context injection (spec task 12.1, Req 3)
from dual_ai_orchestrator.cognitive_plane.roles import (
    EXECUTOR_SYSTEM_PROMPT,
    SEVEN_VERIFIER_CHECKS,
    SUPERVISOR_SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    ConfiguredRoles,
    RoleConfigError,
    RoleOutputError,
    build_executor_prompt,
    build_supervisor_prompt,
    build_verifier_prompt,
    configure_roles,
    constitution_context,
)

# --- Executor role wrapper (spec task 12.2)
from dual_ai_orchestrator.cognitive_plane.executor import (
    BudgetExhaustedError,
    ExecutorAction,
    ExecutorConstraintError,
    ExecutorOutput,
    ExecutorRole,
    ResourceConstraintViolation,
    SandboxViolation,
)

# --- Supervisor role wrapper + structured decision (spec task 12.3)
from dual_ai_orchestrator.cognitive_plane.supervisor import (
    CLAIM_LEVEL_RANK,
    ClaimAssessment,
    SupervisorRole,
)

# --- Verifier role wrapper with input isolation (spec task 12.4)
from dual_ai_orchestrator.cognitive_plane.verifier import (
    VerifierInputError,
    VerifierRole,
)

# --- Claim-strength guardrail + Claim_Drift detection (spec task 17.3)
from dual_ai_orchestrator.cognitive_plane.claim_guard import (
    EVIDENCE_SUFFICIENT_VERDICTS,
    ClaimAdmission,
    ClaimGuard,
)

# --- Hallucination_Flag lifecycle + correction tracking (spec task 17.5)
from dual_ai_orchestrator.cognitive_plane.hallucination_tracker import (
    PERSISTENT_FLAG_CORRECTION_LIMIT,
    FlagRecordResult,
    FlagState,
    HallucinationTracker,
)

# --- Stage-independent Verifier review orchestration (spec task 17.1)
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    ESCALATING_VERDICTS,
    PASSING_VERDICTS,
    StageNotVerifiedError,
    VerificationOrchestrator,
    VerificationOutcome,
)

# --- Two-layer Triage resolution: AI suggestion + hard guardrails (spec task 15.1)
from dual_ai_orchestrator.cognitive_plane.triage import (
    TriageContext,
    TriageResolution,
    resolve_triage,
    resolve_triage_for_action,
)

# --- Orchestrator: loop orchestration + field validation + interception (14.1/14.3/14.5/14.7)
from dual_ai_orchestrator.cognitive_plane.orchestrator import (
    ACTIVE_ROLE_EXECUTOR,
    DECISION_REQUEST_REQUIRED_FIELDS,
    SUPERVISOR_DECISION_REQUIRED_FIELDS,
    ActiveSessionExistsError,
    ApplyResult,
    CycleOutcome,
    CycleStep,
    InterceptResult,
    Orchestrator,
    OrchestratorError,
    StartResult,
    SubmitResult,
)
from dual_ai_orchestrator.cognitive_plane.orchestrator import (
    SessionNotFoundError as OrchestratorSessionNotFoundError,
)

# --- Real tools for Executor agent (vibe coding)
from dual_ai_orchestrator.cognitive_plane.tools import (
    OPENAI_TOOLS,
    TOOLS,
    Tool,
    execute_tool,
    get_tool,
)

__all__ = [
    # Real tools
    "TOOLS",
    "OPENAI_TOOLS",
    "Tool",
    "execute_tool",
    "get_tool",
    # Evidence Firewall (13.1)
    "EvidenceFirewall",
    "EvidenceFirewallError",
    "ClaimRisk",
    "ClaimUnderReview",
    "VERIFIER_PACKAGE_WHITELIST_FIELDS",
    "EVIDENCE_SOURCED_WHITELIST_FIELDS",
    "NARRATIVE_BLOCKLIST_FIELDS",
    "model_family",
    "is_cross_family",
    # Role prompt config / context injection (12.1)
    "EXECUTOR_SYSTEM_PROMPT",
    "SUPERVISOR_SYSTEM_PROMPT",
    "VERIFIER_SYSTEM_PROMPT",
    "SEVEN_VERIFIER_CHECKS",
    "ConfiguredRoles",
    "RoleConfigError",
    "RoleOutputError",
    "configure_roles",
    "constitution_context",
    "build_executor_prompt",
    "build_supervisor_prompt",
    "build_verifier_prompt",
    # Executor (12.2)
    "ExecutorRole",
    "ExecutorAction",
    "ExecutorOutput",
    "ExecutorConstraintError",
    "BudgetExhaustedError",
    "ResourceConstraintViolation",
    "SandboxViolation",
    # Supervisor (12.3)
    "SupervisorRole",
    "ClaimAssessment",
    "CLAIM_LEVEL_RANK",
    # Verifier (12.4)
    "VerifierRole",
    "VerifierInputError",
    # Claim guard (17.3)
    "ClaimGuard",
    "ClaimAdmission",
    "EVIDENCE_SUFFICIENT_VERDICTS",
    # Hallucination tracker (17.5)
    "HallucinationTracker",
    "FlagState",
    "FlagRecordResult",
    "PERSISTENT_FLAG_CORRECTION_LIMIT",
    # Verification orchestrator (17.1)
    "VerificationOrchestrator",
    "VerificationOutcome",
    "StageNotVerifiedError",
    "PASSING_VERDICTS",
    "ESCALATING_VERDICTS",
    # Triage two-layer resolution (15.1)
    "TriageContext",
    "TriageResolution",
    "resolve_triage",
    "resolve_triage_for_action",
    # Orchestrator (14.1/14.3/14.5/14.7)
    "Orchestrator",
    "OrchestratorError",
    "ActiveSessionExistsError",
    "OrchestratorSessionNotFoundError",
    "StartResult",
    "SubmitResult",
    "InterceptResult",
    "ApplyResult",
    "CycleStep",
    "CycleOutcome",
    "DECISION_REQUEST_REQUIRED_FIELDS",
    "SUPERVISOR_DECISION_REQUIRED_FIELDS",
    "ACTIVE_ROLE_EXECUTOR",
]
