"""Control Plane (deterministic, non-AI).

Holds, decides and enforces every safety boundary: liveness monitoring, fault
classification, checkpoints, anti-replay, budget reservation, append-only event
log and human escalation. Concrete components (EventStore, RuntimeGovernor,
LeaseManager, CostSentinel, PermissionGate, ...) are added by later tasks.
"""

from dual_ai_orchestrator.control_plane.fault_state_machine import (
    INITIAL_STATE,
    LEGAL_EDGES,
    LEGAL_TRANSITIONS,
    FsmEvent,
    IllegalTransitionError,
    TransitionResult,
    is_legal_transition,
    legal_events,
    transition_state,
    try_transition,
)

__all__ = [
    "FsmEvent",
    "IllegalTransitionError",
    "TransitionResult",
    "LEGAL_TRANSITIONS",
    "LEGAL_EDGES",
    "INITIAL_STATE",
    "is_legal_transition",
    "legal_events",
    "transition_state",
    "try_transition",
]

# --- Runtime Governor (spec task 4.3) ---------------------------------------
from dual_ai_orchestrator.control_plane.runtime_governor import (
    DEFAULT_STALL_WINDOW_SECONDS,
    Heartbeat,
    RuntimeGovernor,
    StallCheck,
    UnknownTaskError,
)

__all__ += [
    "DEFAULT_STALL_WINDOW_SECONDS",
    "Heartbeat",
    "RuntimeGovernor",
    "StallCheck",
    "UnknownTaskError",
]

# --- Fault classifier (spec task 4.4) ---------------------------------------
from dual_ai_orchestrator.control_plane.fault_classifier import (
    FAULT_SEVERITY_RULES,
    TRANSIENT_FAULT_TYPES,
    FaultClassification,
    FaultDisposition,
    FaultRecorder,
    FaultSignal,
    FaultType,
    build_fault_event,
    classify,
    classify_fault,
)

__all__ += [
    "FaultType",
    "FaultDisposition",
    "FaultSignal",
    "FaultClassification",
    "TRANSIENT_FAULT_TYPES",
    "FAULT_SEVERITY_RULES",
    "classify_fault",
    "classify",
    "build_fault_event",
    "FaultRecorder",
]

# --- Recovery strategy (spec task 4.5) --------------------------------------
from dual_ai_orchestrator.control_plane.recovery_strategy import (
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_FAILURE_THRESHOLD,
    DEFAULT_MAX_RETRIES,
    ActionKind,
    BackoffPolicy,
    CircuitBreaker,
    CircuitState,
    EscalationHook,
    RecordingEscalationHook,
    RecoveryAction,
    RecoveryOutcome,
    RecoveryRequest,
    RecoveryStrategy,
)

__all__ += [
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_FAILURE_THRESHOLD",
    "DEFAULT_COOLDOWN_SECONDS",
    "ActionKind",
    "BackoffPolicy",
    "CircuitState",
    "CircuitBreaker",
    "EscalationHook",
    "RecordingEscalationHook",
    "RecoveryAction",
    "RecoveryOutcome",
    "RecoveryRequest",
    "RecoveryStrategy",
]

# --- Lease Manager (spec task 5.1) ------------------------------------------
from dual_ai_orchestrator.control_plane.lease_manager import (
    DEFAULT_LEASE_TTL_SECONDS,
    CommitOutcome,
    LeaseHeldError,
    LeaseManager,
)

__all__ += [
    "DEFAULT_LEASE_TTL_SECONDS",
    "CommitOutcome",
    "LeaseHeldError",
    "LeaseManager",
]

# --- Cost Sentinel: budget reservation lifecycle (spec task 6.1) ------------
from dual_ai_orchestrator.control_plane.cost_sentinel import (
    BudgetAction,
    BudgetActionLevel,
    BudgetDispositionSink,
    BudgetExceededError,
    BudgetHardStopError,
    BudgetLimitType,
    BudgetTotals,
    CostSentinel,
    DEFAULT_ROUTING_POLICY,
    DEGRADED_RATIO,
    HARD_STOP_RATIO,
    RecordingBudgetDispositionSink,
    ReservationNotFoundError,
    ReservationStateError,
    RoutingPolicy,
    RoutingTarget,
    RoutingTargetKind,
    TaskValueClass,
    WARNING_RATIO,
)

__all__ += [
    "BudgetExceededError",
    "BudgetHardStopError",
    "BudgetTotals",
    "BudgetLimitType",
    "BudgetActionLevel",
    "BudgetAction",
    "BudgetDispositionSink",
    "RecordingBudgetDispositionSink",
    "TaskValueClass",
    "RoutingTargetKind",
    "RoutingPolicy",
    "RoutingTarget",
    "DEFAULT_ROUTING_POLICY",
    "WARNING_RATIO",
    "DEGRADED_RATIO",
    "HARD_STOP_RATIO",
    "CostSentinel",
    "ReservationNotFoundError",
    "ReservationStateError",
]

# --- Permission Gate: P0-P4 permission matrix (spec task 7.1) ---------------
from dual_ai_orchestrator.control_plane.permission_gate import (
    P0_ACTIONS,
    P1_ACTIONS,
    P2_ACTIONS,
    P3_ACTIONS,
    P4_ACTIONS,
    SENSITIVE_OP_FLOOR,
    UNCONDITIONAL_ESCALATION_SET,
    Action,
    ActionKind,
    GateOutcome,
    PermissionGate,
    SensitiveOperation,
    classify_permission_level,
    to_control_plane_verdict,
)

__all__ += [
    "ActionKind",
    "SensitiveOperation",
    "Action",
    "GateOutcome",
    "PermissionGate",
    "P0_ACTIONS",
    "P1_ACTIONS",
    "P2_ACTIONS",
    "P3_ACTIONS",
    "P4_ACTIONS",
    "UNCONDITIONAL_ESCALATION_SET",
    "SENSITIVE_OP_FLOOR",
    "classify_permission_level",
    "to_control_plane_verdict",
]

# --- Content Classifier: untrusted content & anti-injection (spec task 7.3) -
from dual_ai_orchestrator.control_plane.content_classifier import (
    INJECTION_MARKER_PATTERNS,
    SOURCE_CONTENT_TYPE,
    UNTRUSTED_EXTERNAL_SOURCES,
    ContentClassifier,
    ContentSource,
    EvidenceOnly,
    TypedContent,
    build_typed_content_row,
    detect_injection_markers,
    enforce_evidence_only,
    is_untrusted,
)

__all__ += [
    "ContentSource",
    "TypedContent",
    "EvidenceOnly",
    "ContentClassifier",
    "UNTRUSTED_EXTERNAL_SOURCES",
    "SOURCE_CONTENT_TYPE",
    "INJECTION_MARKER_PATTERNS",
    "enforce_evidence_only",
    "detect_injection_markers",
    "is_untrusted",
    "build_typed_content_row",
]

# --- Side-Effect Guard: idempotency + exactly/effectively-once (spec task 3.3)
from dual_ai_orchestrator.control_plane.side_effect_guard import (
    IdempotencyDecision,
    ResultRecord,
    SideEffectGuard,
    SideEffectRoute,
    SideEffectSemantics,
    StateTransitionResult,
    TaskNotFoundError,
    compute_result_hash,
    derive_idempotency_key,
)

__all__ += [
    "SideEffectGuard",
    "SideEffectSemantics",
    "IdempotencyDecision",
    "ResultRecord",
    "StateTransitionResult",
    "SideEffectRoute",
    "TaskNotFoundError",
    "derive_idempotency_key",
    "compute_result_hash",
]

# --- Escalation Gateway: Incident_Package construction (spec task 8.1) -------
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    DEFAULT_INCIDENT_OPTIONS,
    ESCALATION_TARGET_STATE,
    INCIDENT_OPTIONS_BY_SET,
    MVP_INCIDENT_OPTIONS,
    EscalationCategory,
    EscalationContext,
    EscalationGateway,
    EscalationOutcome,
    GatewayEscalationHook,
    IncidentOptionSet,
    build_incident_event,
    build_incident_package,
    compute_escalation_key,
)

__all__ += [
    "IncidentOptionSet",
    "DEFAULT_INCIDENT_OPTIONS",
    "MVP_INCIDENT_OPTIONS",
    "INCIDENT_OPTIONS_BY_SET",
    "EscalationCategory",
    "ESCALATION_TARGET_STATE",
    "EscalationContext",
    "EscalationOutcome",
    "build_incident_package",
    "build_incident_event",
    "compute_escalation_key",
    "EscalationGateway",
    "GatewayEscalationHook",
]

# --- Outbox Dispatcher: three-phase outbox + Ambiguous_Outcome (spec task 3.6)
from dual_ai_orchestrator.control_plane.outbox_dispatcher import (
    AmbiguousContext,
    DispatchOutcome,
    IllegalOutboxPhaseError,
    IntentOutcome,
    OutboxDispatcher,
    OutboxError,
    OutboxEscalationHook,
    OutboxPhase,
    OutboxRecord,
    OutboxRecordNotFoundError,
    ReconcileOutcome,
    ReconcileVerdict,
    RecordingOutboxEscalationHook,
)

__all__ += [
    "OutboxPhase",
    "ReconcileVerdict",
    "OutboxError",
    "OutboxRecordNotFoundError",
    "IllegalOutboxPhaseError",
    "OutboxRecord",
    "AmbiguousContext",
    "OutboxEscalationHook",
    "RecordingOutboxEscalationHook",
    "IntentOutcome",
    "DispatchOutcome",
    "ReconcileOutcome",
    "OutboxDispatcher",
]

# --- Recovery Coordinator: resume w/o repeating cycles/effects (spec task 3.8)
from dual_ai_orchestrator.control_plane.recovery_coordinator import (
    OutboxResolution,
    RecoveryCoordinator,
    RecoveryPlan,
    RecoveryProbe,
    TaskStateResolver,
)

__all__ += [
    "RecoveryProbe",
    "TaskStateResolver",
    "OutboxResolution",
    "RecoveryPlan",
    "RecoveryCoordinator",
]

# --- Constitution Manager: change-request grading & protected fields (task 11.4)
from dual_ai_orchestrator.control_plane.constitution_manager import (
    AI_ACTOR_TYPES,
    ApprovalResult,
    ChangeOutcome,
    ChangeType,
    ConstitutionManager,
    Disposition,
    classify_change_type,
)

__all__ += [
    "ChangeType",
    "Disposition",
    "AI_ACTOR_TYPES",
    "classify_change_type",
    "ChangeOutcome",
    "ApprovalResult",
    "ConstitutionManager",
]

# --- Provider failover: control-plane independence (spec task 10.3) ---------
from dual_ai_orchestrator.control_plane.provider_failover import (
    HealthChecker,
    ProviderFailoverCoordinator,
    ProviderPool,
    ProviderProbe,
    ProviderSelection,
    SelectionStatus,
    safe_health_check,
)

__all__ += [
    "safe_health_check",
    "HealthChecker",
    "ProviderPool",
    "ProviderProbe",
    "SelectionStatus",
    "ProviderSelection",
    "ProviderFailoverCoordinator",
]

# --- Deadlock Detector: cognitive deadlock detection (spec task 18.1) --------
from dual_ai_orchestrator.control_plane.deadlock_detector import (
    DEFAULT_BREAK_PLAN,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_WINDOW,
    BreakAttempt,
    BreakOutcome,
    BreakStrategy,
    CycleObservation,
    DeadlockDetector,
    DeadlockFeature,
    DeadlockSignal,
    normalize_tokens,
    text_similarity,
)

__all__ += [
    "DeadlockFeature",
    "BreakStrategy",
    "DEFAULT_BREAK_PLAN",
    "DEFAULT_WINDOW",
    "DEFAULT_SIMILARITY_THRESHOLD",
    "CycleObservation",
    "DeadlockSignal",
    "BreakAttempt",
    "BreakOutcome",
    "normalize_tokens",
    "text_similarity",
    "DeadlockDetector",
]

# --- Degraded Running: degraded-run constraints + re-review (spec task 19.1) -
from dual_ai_orchestrator.control_plane.degraded_running import (
    CRITICAL_CLAIM_ACTION_KINDS,
    ENTRY_DEGRADED_REVIEW_PENDING,
    ENTRY_DEGRADED_REVIEW_RETRIGGERED,
    IRREVERSIBLE_ACTION_KINDS,
    DegradedDecision,
    DegradedRunningGuard,
    DegradedViolation,
    PendingReview,
    ReReviewBatch,
    ReviewMark,
    is_irreversible_operation,
    modifies_critical_claim,
)

__all__ += [
    "ENTRY_DEGRADED_REVIEW_PENDING",
    "ENTRY_DEGRADED_REVIEW_RETRIGGERED",
    "CRITICAL_CLAIM_ACTION_KINDS",
    "IRREVERSIBLE_ACTION_KINDS",
    "DegradedViolation",
    "DegradedDecision",
    "ReviewMark",
    "PendingReview",
    "ReReviewBatch",
    "modifies_critical_claim",
    "is_irreversible_operation",
    "DegradedRunningGuard",
]

# --- Human Control: stop/resume/Directive + Intervention_Point (spec task 22.1)
from dual_ai_orchestrator.control_plane.human_control import (
    DIRECTIVE_MAX_LEN,
    DIRECTIVE_MIN_LEN,
    ArtifactEditResult,
    ConfirmationResult,
    ControlErrorCode,
    DirectiveResult,
    HumanControl,
    HumanControlError,
    InterventionResult,
    ResumeResult,
    SessionNotFoundError,
    StopResult,
)

__all__ += [
    "DIRECTIVE_MIN_LEN",
    "DIRECTIVE_MAX_LEN",
    "HumanControlError",
    "SessionNotFoundError",
    "ControlErrorCode",
    "StopResult",
    "ResumeResult",
    "DirectiveResult",
    "ArtifactEditResult",
    "InterventionResult",
    "ConfirmationResult",
    "HumanControl",
]
