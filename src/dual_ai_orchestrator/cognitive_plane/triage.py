"""Two-layer Triage resolution: AI suggestion + deterministic hard guardrails.

This module realises design.md "Triage 分流逻辑：AI 建议 + 确定性硬护栏（经
Permission_Gate 统一裁定）" and Requirements 7.2, 7.5, 8.1-8.6. It is **pure
deterministic control-flow logic**: it performs no AI call and makes no semantic
judgement. The Supervisor (an AI role) only ever *suggests* a
:class:`~dual_ai_orchestrator.common.models.Triage`; the control plane decides
the final value, and the AI can never override a hard guardrail (R31.8 / R4.8).

The final :class:`Triage` is decided by **two layers**, the deterministic
guardrail taking strict priority over the AI suggestion:

* **Layer 1 - deterministic hard guardrails (cannot be overridden by AI).**
  The hard guardrail is the :class:`~dual_ai_orchestrator.control_plane.PermissionGate`
  verdict: a gate verdict of ``FORCE_ESCALATION`` (i.e. the action classified
  P3/P4 or hit the unconditional forced-escalation set) forces
  ``Triage.ESCALATE_HUMAN`` regardless of the Supervisor's suggestion
  (R8.1/8.2/8.3/8.5, R31.5/31.6/31.7). Two further deterministic escalation
  triggers join it: the Executor and Supervisor failing to converge for two
  consecutive rounds (R8.6) and an external side effect whose outcome is
  uncertain / ambiguous (R8.7).
* **Layer 2 - adopt the Supervisor's AI suggestion.** If no hard guardrail
  fires, the Supervisor's own :class:`Triage`
  (``AUTO_DECIDE`` / ``REQUEST_EVIDENCE`` / ``ESCALATE_HUMAN``; R7.2/7.3/7.4) is
  adopted as-is.

Design intent: **the AI gives advice, the control plane makes the binding
ruling.** Even if the Supervisor hallucinates an "external publish" into
``AUTO_DECIDE``, the :class:`PermissionGate` still forces escalation (R31.8: AI
cannot override the permission ruling).

The result is always **exactly one** of the three mutually exclusive, exhaustive
:class:`Triage` values (R7.2): every hard-guardrail branch returns
``ESCALATE_HUMAN``, and the fall-through returns the Supervisor's ``triage``
which is itself constrained by the enum to one of the three classes.

This module reuses the existing :class:`PermissionGate` (spec task 7.1) for the
permission ruling - it never re-implements permission classification. The pure
:func:`resolve_triage` takes an already-computed gate verdict and writes nothing;
the convenience :func:`resolve_triage_for_action` invokes the gate (which records
its own ``PERMISSION_DECIDED`` event) and then delegates to :func:`resolve_triage`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from dual_ai_orchestrator.common.models import (
    ControlPlaneVerdict,
    SupervisorDecision,
    Task,
    Triage,
)
from dual_ai_orchestrator.control_plane.permission_gate import (
    Action,
    GateOutcome,
    PermissionGate,
)

__all__ = [
    "TriageContext",
    "TriageResolution",
    "resolve_triage",
    "resolve_triage_for_action",
]


@dataclass(frozen=True, slots=True)
class TriageContext:
    """Deterministic, non-permission escalation signals for a Decision_Request.

    These signals are not part of the :class:`Task` model (they describe the
    decision-resolution loop rather than the task's persisted state) so they are
    supplied explicitly to keep the resolver pure and total.

    Attributes
    ----------
    nonconvergence_rounds:
        How many consecutive rounds the Executor and Supervisor have failed to
        converge on this Decision_Request. ``>= 2`` forces escalation (R8.6).
    side_effect_ambiguous_outcome:
        Whether an external side effect for this decision entered an
        Ambiguous_Outcome (executed-or-not undecidable; Req 26). ``True`` forces
        escalation and forbids auto-retry (R8.7).
    """

    nonconvergence_rounds: int = 0
    side_effect_ambiguous_outcome: bool = False


@dataclass(frozen=True, slots=True)
class TriageResolution:
    """The resolved :class:`Triage` plus the :class:`GateOutcome` that produced it.

    ``gate_outcome`` is the full deterministic permission ruling (verdict,
    four-valued Control_Plane_Verdict, any reservation and the persisted
    ``PERMISSION_DECIDED`` event) that fed layer 1, kept for traceability /
    ledgering by the caller.
    """

    triage: Triage
    gate_outcome: GateOutcome


def resolve_triage(
    supervisor_decision: SupervisorDecision,
    *,
    gate_verdict: ControlPlaneVerdict | None = None,
    context: TriageContext | None = None,
) -> Triage:
    """Resolve the final :class:`Triage` from the two layers (R7.2, R8.1-8.6).

    Pure, total and AI-free. ``gate_verdict`` is the four-valued
    Control_Plane_Verdict already produced by the :class:`PermissionGate` for the
    decision's action (``None`` when the decision has no permission-gated
    action, in which case the permission guardrail simply contributes nothing).
    ``context`` carries the R8.6 / R8.7 escalation signals (``None`` is treated
    as "no extra signals").

    The hard guardrails (layer 1) take strict priority and **cannot be overridden
    by the Supervisor's suggestion** (R31.8): any of them forces
    ``ESCALATE_HUMAN``. Only when none fires is the Supervisor's own ``triage``
    adopted (layer 2). The return is always exactly one of the three
    :class:`Triage` values.
    """
    ctx = context or TriageContext()

    # --- Layer 1: deterministic hard guardrails (AI cannot override). --------
    # Hard guardrail == PermissionGate ruling: P3/P4 or the unconditional
    # forced-escalation set map to FORCE_ESCALATION (R8.1/8.2/8.3/8.5,
    # R31.5/31.6/31.7).
    if gate_verdict is ControlPlaneVerdict.FORCE_ESCALATION:
        return Triage.ESCALATE_HUMAN
    # R8.6: two consecutive non-converging rounds.
    if ctx.nonconvergence_rounds >= 2:
        return Triage.ESCALATE_HUMAN
    # R8.7: uncertain / ambiguous external side-effect outcome.
    if ctx.side_effect_ambiguous_outcome:
        return Triage.ESCALATE_HUMAN

    # --- Layer 2: adopt the Supervisor's AI suggestion (R7.2/7.3/7.4). -------
    return supervisor_decision.triage


def resolve_triage_for_action(
    supervisor_decision: SupervisorDecision,
    *,
    gate: PermissionGate,
    action: Action,
    context: TriageContext | None = None,
    task: Task | None = None,
    now: datetime | None = None,
) -> TriageResolution:
    """Gate ``action`` via the :class:`PermissionGate`, then resolve the Triage.

    Convenience wrapper that reuses the existing :class:`PermissionGate` (spec
    task 7.1) to obtain the layer-1 hard-guardrail verdict - it does not
    re-implement permission classification. ``task`` is forwarded to the gate
    (required only for a P2 action that needs a Budget_Reservation). The gate
    records its own ``PERMISSION_DECIDED`` event; this function adds no further
    state writes. Returns both the resolved :class:`Triage` and the
    :class:`GateOutcome` for traceability.
    """
    outcome = gate.gate(action, task=task, now=now)
    triage = resolve_triage(
        supervisor_decision,
        gate_verdict=outcome.control_plane_verdict,
        context=context,
    )
    return TriageResolution(triage=triage, gate_outcome=outcome)
