"""Core domain data types and enums (spec task 1.2).

Pure data contracts for the dual-AI research orchestrator, defined with
**Pydantic v2**. This module contains *structure and field constraints only*
(``min_length`` / ``max_length`` / ``ge`` / ``le`` / ``Literal`` enums and
``ConfigDict`` immutability flags) - no behavioral / business logic.

The definitions track design.md "Data Models" verbatim where it specifies
fields and constraints. A small number of *supporting* value objects that the
design references but does not spell out (``ProviderRef``, ``ActorRef``,
``Option``, ``ClaimPolicy``, ``ResourceConstraint``, ``CheckpointRef``,
``Artifact``, ``Cycle``) are defined here as minimal structural contracts so
that the core types are importable and instantiable by every plane.

Sections:
    1. Enums (Triage, ClaimLevel, side-effect / task-state / permission /
       content / event / fault enums).
    2. Supporting value objects.
    3. Core domain models.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# 1. Enums
# ---------------------------------------------------------------------------


class Triage(str, Enum):
    """R7.2 Supervisor triage - mutually exclusive, exhaustive."""

    AUTO_DECIDE = "AUTO_DECIDE"
    REQUEST_EVIDENCE = "REQUEST_EVIDENCE"
    ESCALATE_HUMAN = "ESCALATE_HUMAN"


class ControlPlaneVerdict(str, Enum):
    """R4.7 four-valued deterministic verdict the Control_Plane produces for
    every AI-proposed action.

    ``REQUEST_EVIDENCE`` is produced by the Supervisor Triage (Req 7); the other
    three (``ALLOW_EXECUTION`` / ``FORCE_ESCALATION`` / ``REJECT_EXECUTION``) are
    produced by deterministic checks such as the :class:`PermissionGate`. The
    enum lists all four values so the type is complete and shared, but the
    Permission_Gate only ever maps a :class:`PermissionVerdict` onto the latter
    three (see ``permission_gate.to_control_plane_verdict``).
    """

    ALLOW_EXECUTION = "ALLOW_EXECUTION"
    REQUEST_EVIDENCE = "REQUEST_EVIDENCE"
    FORCE_ESCALATION = "FORCE_ESCALATION"
    REJECT_EXECUTION = "REJECT_EXECUTION"


class ClaimLevel(str, Enum):
    """Evidence-firewall claim strength ladder (Req 30)."""

    OBSERVATION = "observation"
    INTERPRETATION = "interpretation"
    MECHANISM_HYPOTHESIS = "mechanism_hypothesis"
    PROVEN_CONCLUSION = "proven_conclusion"


class SideEffectClass(str, Enum):
    """R15.1 / Req 26 - which side-effect safety semantics a task follows."""

    INTERNAL_STATE = "Internal_State"
    IDEMPOTENT_EXTERNAL = "Idempotent_External_Effect"
    NON_IDEMPOTENT_EXTERNAL = "Non_Idempotent_External_Effect"


class SideEffectLevel(str, Enum):
    """Reversibility / cost tier of a side effect."""

    PURE = "PURE"
    REVERSIBLE_WRITE = "REVERSIBLE_WRITE"
    IRREVERSIBLE_COSTLY = "IRREVERSIBLE_COSTLY"


class TaskState(str, Enum):
    """R11.1 task fault state machine states (incl. Req 26 addition)."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUSPECTED_STALL = "SUSPECTED_STALL"
    RECOVERING = "RECOVERING"
    DEGRADED_RUNNING = "DEGRADED_RUNNING"
    PAUSED_NEEDS_HUMAN = "PAUSED_NEEDS_HUMAN"
    PAUSED_AMBIGUOUS_OUTCOME = "PAUSED_AMBIGUOUS_OUTCOME"  # R11.9 / R26.6


class PermissionLevel(str, Enum):
    """Req 31 permission matrix P0-P4."""

    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class ContentType(str, Enum):
    """Req 32 content classification for prompt-injection defence."""

    INSTRUCTION = "Instruction"
    EVIDENCE = "Evidence"
    ARTIFACT = "Artifact"
    TOOL_OUTPUT = "Tool_Output"
    UNTRUSTED_EXTERNAL = "Untrusted_External_Content"


class FaultSeverity(str, Enum):
    """Req 12 fault severity tiers."""

    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


class EventType(str, Enum):
    """R33.2 unified event type set (extensible)."""

    DECISION_REQUESTED = "DECISION_REQUESTED"
    DECISION_APPROVED = "DECISION_APPROVED"
    EVIDENCE_REQUIRED = "EVIDENCE_REQUIRED"
    HUMAN_ESCALATED = "HUMAN_ESCALATED"
    EXPERIMENT_STARTED = "EXPERIMENT_STARTED"
    EXPERIMENT_COMPLETED = "EXPERIMENT_COMPLETED"
    CHECKPOINT_CREATED = "CHECKPOINT_CREATED"
    LEASE_ACQUIRED = "LEASE_ACQUIRED"
    LEASE_EXPIRED = "LEASE_EXPIRED"
    MODEL_CALL_RESERVED = "MODEL_CALL_RESERVED"
    MODEL_CALL_SETTLED = "MODEL_CALL_SETTLED"
    BUDGET_THRESHOLD_CROSSED = "BUDGET_THRESHOLD_CROSSED"  # R17.2/17.3/17.4 disposition
    MODEL_ROUTED = "MODEL_ROUTED"  # R17.5-17.9 value-aware routing disposition
    INCIDENT_CREATED = "INCIDENT_CREATED"
    INCIDENT_RESOLVED = "INCIDENT_RESOLVED"
    # R16.7 / R8.9: a repeat escalation for an escalation_key with an already
    # open Incident is suppressed (attached to the existing Incident) rather
    # than creating a new one; the suppression is recorded as this event.
    INCIDENT_DUPLICATE_SUPPRESSED = "INCIDENT_DUPLICATE_SUPPRESSED"
    OUTBOX_DISPATCHED = "OUTBOX_DISPATCHED"
    OUTBOX_RECONCILED = "OUTBOX_RECONCILED"
    CONSTITUTION_CHANGE_REQUEST = "CONSTITUTION_CHANGE_REQUEST"
    CORRECTION_APPENDED = "CORRECTION_APPENDED"
    # Control-plane supplements (design.md: "可扩展").
    PERMISSION_DECIDED = "PERMISSION_DECIDED"
    STATE_TRANSITION_REJECTED = "STATE_TRANSITION_REJECTED"
    HALLUCINATION_FLAGGED = "HALLUCINATION_FLAGGED"
    # R21.4: a human operator adds a trusted Directive to the Project context
    # while the Work_Session is paused. Appended to the unified event stream so
    # the Project context is durable, append-only and replayable (Req 33).
    HUMAN_DIRECTIVE_ADDED = "HUMAN_DIRECTIVE_ADDED"
    # R18.2 / R18.5: a cognitive deadlock (Epistemic_Deadlock) is triggered or
    # released. Both events project into *both* the Decision_Ledger and the
    # Incident_Ledger (R18.5 requires recording to both).
    DEADLOCK_DETECTED = "DEADLOCK_DETECTED"
    DEADLOCK_RESOLVED = "DEADLOCK_RESOLVED"
    # Research-plan lifecycle (web Auto tab 论文阶段规划器). The plan and the
    # current stage are *derived* from these append-only events so a reopened
    # project recovers exactly where it left off (0→100 里程碑式推进).
    PLAN_CREATED = "PLAN_CREATED"
    STAGE_ENTERED = "STAGE_ENTERED"
    STAGE_COMPLETED = "STAGE_COMPLETED"


# ---------------------------------------------------------------------------
# 2. Supporting value objects
#    (referenced by design.md's Data Models but not spelled out there; defined
#     here as minimal structural contracts so core types are instantiable.)
# ---------------------------------------------------------------------------


class ProviderRef(BaseModel):
    """Reference to a concrete provider/model instance.

    Used to enforce Executor != Supervisor model instance (R1.5) downstream;
    here it is a pure value object. Serialized to TEXT in the projects table.
    """

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class ActorRef(BaseModel):
    """Who performed / proposed an action (mirrors Event.actor_* fields)."""

    actor_type: Literal["executor", "supervisor", "verifier", "control_plane", "human"]
    actor_id: str = Field(min_length=1)


class Option(BaseModel):
    """A single A/B/C option inside a DecisionRequest (R6.1)."""

    option_id: str = Field(min_length=1)
    description: str = Field(min_length=1)


class ClaimPolicy(BaseModel):
    """Constitution claim policy (R2.5) governing allowed claim strength."""

    max_claim_level: ClaimLevel
    require_evidence_for_proven: bool = True


class ResourceConstraint(BaseModel):
    """Constitution resource guardrails (R2.4).

    Per design, injected constitution constraints may only express non-GPU
    work guardrails, hence ``allow_gpu`` defaults to ``False``.
    """

    allow_gpu: bool = False
    notes: str = ""


class CheckpointRef(BaseModel):
    """Reference to an atomic checkpoint (Req 24)."""

    checkpoint_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    cycle_seq: int = Field(ge=0)


class Artifact(BaseModel):
    """Versioned artifact (R23.1 / R23.2)."""

    artifact_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    cycle_seq: int | None = None
    content: str
    created_at: datetime


# ---------------------------------------------------------------------------
# 3. Core domain models
# ---------------------------------------------------------------------------


class Project(BaseModel):
    project_id: str = Field(min_length=1)
    goal: str = Field(min_length=1, max_length=2000)  # R1.1
    field: str = Field(min_length=1, max_length=500)  # R1.1
    artifact_type: str  # must be a member of a predefined set (R1.8)
    iteration_limit: int = Field(default=20, ge=1, le=100)  # R1.3/R1.4/R1.7
    executor_provider: ProviderRef
    supervisor_provider: ProviderRef
    # None -> run on Supervisor backend in a memoryless session (R1.9).
    verifier_provider: ProviderRef | None = None


class ProjectConstitution(BaseModel):
    version: int = Field(ge=1)  # R29.1 monotonically increasing
    identity: str = Field(min_length=1)  # five required fields (R2.1/R2.2)
    central_question: str = Field(min_length=1)  # Protected (R29.4)
    primary_claim: str = Field(min_length=1)  # Protected (R29.4)
    publication_target: str = Field(min_length=1)  # Protected (R29.4)
    ethics_policy: str = Field(min_length=1)  # Protected (R29.4)
    claim_policy: ClaimPolicy
    priority: list[str]
    resource_constraints: ResourceConstraint


# R29.4 deterministic interception set of protected constitution fields.
PROTECTED_CONSTITUTION_FIELDS: frozenset[str] = frozenset(
    {"central_question", "primary_claim", "publication_target", "ethics_policy"}
)


class ConstitutionChangeRequest(BaseModel):  # R29.3
    ccr_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    target_fields: list[str]
    change_type: Literal[
        "wording_refinement",
        "execution_constraint",
        "budget_change",
        "primary_claim_change",
        "publication_target_change",
        "academic_boundary_change",
    ]
    proposed_by: ActorRef
    approval: Literal["pending", "auto_approved", "human_approved", "rejected"] = "pending"


class WorkSession(BaseModel):
    session_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    status: Literal["RUNNING", "PAUSED", "NEEDS_HUMAN", "COMPLETED"]
    completed_cycles: int = Field(default=0, ge=0)
    iteration_limit: int = Field(ge=1, le=100)


class DecisionRequest(BaseModel):  # R6.1 fixed fields, none may be missing
    current_objective: str = Field(min_length=1)
    completed: str
    decision_to_make: str = Field(min_length=1)
    options: list[Option]  # A/B/C
    evidence_per_option: dict[str, str]
    cost_and_duration: str
    reversibility: str
    main_uncertainty: str
    recommended_choice: str
    if_postponed: str


class SupervisorDecision(BaseModel):  # R7.1 fixed fields, none may be missing
    decision: str = Field(min_length=1)
    why: str
    missing_evidence: str
    required_validation: str
    allowed_actions: list[str]
    forbidden_shortcuts: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    escalate_to_human: bool
    triage: Triage  # R7.2 exactly one class


class VerifierPackage(BaseModel):  # R30.1 sole structured input (whitelist)
    # extra=forbid: prevent narrative fields from leaking in.
    model_config = ConfigDict(frozen=True, extra="forbid")

    constitution_version: int = Field(ge=1)
    claim_under_review: str = Field(min_length=1)
    claim_level: ClaimLevel
    raw_evidence_references: list[str]
    experiment_configs: list[str]
    result_hashes: list[str]
    statistical_summaries: dict[str, float]
    relevant_citations: list[str]
    known_limitations: list[str]
    requested_verdict_schema: dict


class VerifierVerdict(BaseModel):  # R30.3 / R30.4
    verdict: Literal[
        "supported",
        "weakly_supported",
        "unsupported",
        "contradicted",
        "insufficient_evidence",
    ]
    simpler_explanations: str  # mandatory triple
    falsification_condition: str
    proven_claim_level: ClaimLevel


class Task(BaseModel):
    task_id: str = Field(min_length=1)
    attempt_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)  # R15.1
    side_effect_level: SideEffectLevel
    side_effect_class: SideEffectClass  # R15.1 / Req 26
    checkpoint_before_execution: CheckpointRef | None = None
    result_hash: str | None = None  # R15.5
    state: TaskState


class Lease(BaseModel):  # Req 28
    lease_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    worker_id: str = Field(min_length=1)
    lease_expire_at: datetime
    fencing_token: int = Field(ge=0)  # R28.1 monotonically increasing


class BudgetReservation(BaseModel):  # Req 27
    reservation_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    estimated_upper_bound: float = Field(ge=0.0)
    actual_cost: float | None = Field(default=None, ge=0.0)
    status: Literal["reserved", "committed", "released", "failed"] = "reserved"


class PermissionVerdict(BaseModel):  # Req 31
    level: PermissionLevel
    # decision maps deterministically to the 4-valued Control_Plane_Verdict (R4.7):
    #   ALLOW / ALLOW_AND_LEDGER / ALLOW_WITH_RESERVATION -> ALLOW_EXECUTION
    #   ESCALATE_HUMAN                                     -> FORCE_ESCALATION
    #   REJECT                                             -> REJECT_EXECUTION
    #   (REQUEST_EVIDENCE is produced by Supervisor Triage, not here.)
    decision: Literal[
        "ALLOW", "ALLOW_AND_LEDGER", "ALLOW_WITH_RESERVATION", "ESCALATE_HUMAN", "REJECT"
    ]
    reason: str


class Cycle(BaseModel):
    cycle_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    seq: int = Field(ge=0)
    decision_request: DecisionRequest | None = None
    supervisor_decision: SupervisorDecision | None = None
    created_at: datetime


class Event(BaseModel):  # R33.1 immutable audit record
    model_config = ConfigDict(frozen=True)

    event_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    task_id: str | None
    event_type: EventType
    payload_json: dict
    created_at: datetime  # millisecond precision
    actor_type: Literal["executor", "supervisor", "verifier", "control_plane", "human"]
    actor_id: str = Field(min_length=1)
    constitution_version: int = Field(ge=1)  # R29.2 bind active version
    correlation_id: str = Field(min_length=1)
    causation_id: str | None  # R33.5 causal predecessor


class HallucinationFlag(BaseModel):  # R10.1 / R10.2
    flag_id: str = Field(min_length=1)
    flagged_content_ref: str = Field(min_length=1)
    violated_constraint_or_source: str
    created_at: datetime
    resolved: bool = False
    correction_rounds: int = Field(default=0, ge=0)  # R10.5 -> pause at 3


class IncidentPackage(BaseModel):  # R16.1 fixed fields
    incident_id: str = Field(min_length=1)
    project: str
    current_task: str
    failure_category: str
    what_happened: str
    what_completed: str
    irreversible_occurred: bool  # R16.6 explicit
    provider_side_uncertainty: bool = False  # R26.9 honest provider-side boundary
    system_status: str
    suggested_human_action: str
    safe_resume_point: CheckpointRef
    options: list[str]  # R16.2 / R25.4


class Budget(BaseModel):
    monthly_limit: float = Field(ge=0.0)  # R17.1
    project_limit: float = Field(ge=0.0)
    daily_limit: float = Field(ge=0.0)
    hard_budget: float = Field(ge=0.0)  # Req 27 hard cap, not AI-modifiable
