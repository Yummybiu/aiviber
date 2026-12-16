"""Property 16 - Triage is mutually exclusive and exhaustive: every resolution
falls into exactly one of the three classes (spec task 15.3).

# Feature: dual-ai-research-orchestrator, Property 16

**Validates: Requirements 7.2, 25.2**

For any Supervisor_Decision, any Permission_Gate verdict and any escalation
context, :func:`resolve_triage` returns exactly one of the three mutually
exclusive, exhaustive :class:`Triage` classes (``AUTO_DECIDE`` /
``REQUEST_EVIDENCE`` / ``ESCALATE_HUMAN``), and the choice is consistent with the
two-layer rule (a fired hard guardrail -> ``ESCALATE_HUMAN``; otherwise the
Supervisor's suggestion stands). The resolution is deterministic.

This resolver is pure deterministic control-plane logic; the Supervisor decision
is a deterministic stub, so no Provider call is involved.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.cognitive_plane import TriageContext, resolve_triage
from dual_ai_orchestrator.common.models import (
    ControlPlaneVerdict,
    SupervisorDecision,
    Triage,
)

_ALL_TRIAGE = list(Triage)
_VERDICTS = [None] + list(ControlPlaneVerdict)


def _decision(triage: Triage, confidence: float, escalate: bool) -> SupervisorDecision:
    return SupervisorDecision(
        decision="proceed",
        why="because",
        missing_evidence="",
        required_validation="",
        allowed_actions=["a"],
        forbidden_shortcuts=[],
        confidence=confidence,
        escalate_to_human=escalate,
        triage=triage,
    )


@settings(max_examples=100)
@given(
    suggested=st.sampled_from(_ALL_TRIAGE),
    verdict=st.sampled_from(_VERDICTS),
    nonconvergence_rounds=st.integers(min_value=0, max_value=6),
    ambiguous=st.booleans(),
    confidence=st.floats(min_value=0.0, max_value=1.0),
    escalate=st.booleans(),
)
def test_triage_is_exactly_one_class(
    suggested, verdict, nonconvergence_rounds, ambiguous, confidence, escalate
) -> None:
    sd = _decision(suggested, confidence, escalate)
    ctx = TriageContext(
        nonconvergence_rounds=nonconvergence_rounds,
        side_effect_ambiguous_outcome=ambiguous,
    )

    result = resolve_triage(sd, gate_verdict=verdict, context=ctx)

    # R7.2 / R25.2: exactly one of the three mutually exclusive, exhaustive classes.
    assert result in _ALL_TRIAGE

    # consistency with the documented two-layer rule.
    guardrail_fires = (
        verdict is ControlPlaneVerdict.FORCE_ESCALATION
        or nonconvergence_rounds >= 2
        or ambiguous
    )
    if guardrail_fires:
        assert result is Triage.ESCALATE_HUMAN
    else:
        assert result is suggested

    # determinism: identical inputs -> identical class.
    assert resolve_triage(sd, gate_verdict=verdict, context=ctx) is result
