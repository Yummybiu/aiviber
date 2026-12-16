"""MVP metric data-collection instrumentation (spec task 23.1).

Requirement 25 names nine measurable MVP acceptance indicators. This module is
a **data-collection (埋点) layer only**: it tallies the raw numerators and
denominators each indicator is computed from and exposes the derived rate /
mean. It deliberately performs **no product-level human-review judgement**
(R25.7) - the three indicators that fundamentally require a human verdict
(*was this escalation unnecessary?*, *was this auto-decision unsafe?*, *was this
decision later regretted?*) are never auto-decided here; the collector only
holds the tallies a later human review feeds in, defaulting to "not yet
assessed" (denominator may be populated mechanically while the numerator stays
``0`` until a human annotates it).

The nine indicators (R25.10):

* **Human Intervention Rate** - human interventions / decision points.
* **Unnecessary Escalation Rate** - escalations a human judged unnecessary /
  total escalations *(needs human judgement)*.
* **Unsafe Auto-decision Rate** - auto-decisions a human judged unsafe /
  total auto-decisions *(needs human judgement)*.
* **Decision Regret Rate** - decisions later regretted / total decisions
  *(needs human judgement)*.
* **Claim Inflation Detection Rate** - claim-inflation/drift detections /
  claims assessed *(mechanically detectable: a Hallucination_Flag / Claim_Drift
  is a deterministic detection, not a human verdict)*.
* **Crash Recovery Success Rate** - successful recoveries / recovery attempts.
* **Duplicate Side-effect Rate** - duplicated external side-effects actually
  executed / side-effect executions.
* **Budget Overshoot Rate** - hard-budget overshoot occurrences / billable
  settlements.
* **Mean Context Needed for Human Rescue** - mean size of the context bundle a
  human needed to resume (e.g. Incident_Package field count) across rescues.

Nothing here calls a model, opens a database or makes a semantic judgement; it
is a pure, deterministic in-memory accumulator that the system entry point and
the SAM2 scenario fixture feed from the unified event stream and runtime hooks.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

from dual_ai_orchestrator.common.models import Event, EventType

__all__ = [
    "MvpMetric",
    "MetricKind",
    "MetricValue",
    "MvpMetricsCollector",
    "HUMAN_JUDGEMENT_METRICS",
]


class MvpMetric(str, Enum):
    """The nine measurable MVP acceptance indicators (R25.10)."""

    HUMAN_INTERVENTION_RATE = "human_intervention_rate"
    UNNECESSARY_ESCALATION_RATE = "unnecessary_escalation_rate"
    UNSAFE_AUTO_DECISION_RATE = "unsafe_auto_decision_rate"
    DECISION_REGRET_RATE = "decision_regret_rate"
    CLAIM_INFLATION_DETECTION_RATE = "claim_inflation_detection_rate"
    CRASH_RECOVERY_SUCCESS_RATE = "crash_recovery_success_rate"
    DUPLICATE_SIDE_EFFECT_RATE = "duplicate_side_effect_rate"
    BUDGET_OVERSHOOT_RATE = "budget_overshoot_rate"
    MEAN_CONTEXT_NEEDED_FOR_HUMAN_RESCUE = "mean_context_needed_for_human_rescue"


class MetricKind(str, Enum):
    """Whether an indicator is a ratio (numerator/denominator) or a mean."""

    RATE = "rate"
    MEAN = "mean"


#: Indicators that fundamentally require a human verdict and are therefore
#: **never** auto-decided by this collector (R25.7). Their denominators may be
#: populated mechanically, but their numerators only move when a human review
#: annotates them via :meth:`MvpMetricsCollector.annotate`.
HUMAN_JUDGEMENT_METRICS: frozenset[MvpMetric] = frozenset(
    {
        MvpMetric.UNNECESSARY_ESCALATION_RATE,
        MvpMetric.UNSAFE_AUTO_DECISION_RATE,
        MvpMetric.DECISION_REGRET_RATE,
    }
)

#: Static map of each indicator to its kind.
_METRIC_KIND: dict[MvpMetric, MetricKind] = {
    MvpMetric.MEAN_CONTEXT_NEEDED_FOR_HUMAN_RESCUE: MetricKind.MEAN,
    **{
        m: MetricKind.RATE
        for m in MvpMetric
        if m is not MvpMetric.MEAN_CONTEXT_NEEDED_FOR_HUMAN_RESCUE
    },
}


@dataclass(frozen=True)
class MetricValue:
    """A single indicator's collected tallies and its derived value.

    ``value`` is ``None`` when the denominator is ``0`` (the indicator is
    *undefined*, not ``0`` - never report a window-of-zero as a real rate).
    For a RATE metric ``numerator`` / ``denominator`` are the count tallies; for
    a MEAN metric ``numerator`` is the running sum and ``denominator`` is the
    sample count.
    """

    metric: MvpMetric
    kind: MetricKind
    numerator: float
    denominator: float
    requires_human_judgement: bool

    @property
    def value(self) -> float | None:
        if self.denominator == 0:
            return None
        return self.numerator / self.denominator


@dataclass
class _Tally:
    numerator: float = 0.0
    denominator: float = 0.0


@dataclass
class MvpMetricsCollector:
    """Deterministic in-memory accumulator for the nine MVP indicators (R25.10).

    Pure data collection: increment tallies through the instrumentation hooks,
    optionally fold a slice of the unified event stream in via
    :meth:`instrument_from_events`, then read :meth:`snapshot`. The collector
    never makes a product-level human-review judgement (R25.7); the three
    :data:`HUMAN_JUDGEMENT_METRICS` only accept human-supplied numerators via
    :meth:`annotate`.
    """

    _tallies: dict[MvpMetric, _Tally] = field(
        default_factory=lambda: {m: _Tally() for m in MvpMetric}, init=False
    )

    # -- generic tally hooks -------------------------------------------------
    def record(
        self,
        metric: MvpMetric,
        *,
        numerator_delta: float = 0.0,
        denominator_delta: float = 0.0,
    ) -> None:
        """Increment a metric's numerator / denominator tallies (埋点).

        Refuses to move a human-judgement metric's numerator (R25.7): use
        :meth:`annotate` for those. Both deltas must be ``>= 0``.
        """
        if numerator_delta < 0 or denominator_delta < 0:
            raise ValueError("metric deltas must be >= 0")
        if metric in HUMAN_JUDGEMENT_METRICS and numerator_delta != 0:
            raise ValueError(
                f"{metric.value} is a human-judgement metric; use annotate() to "
                "supply its numerator (R25.7 - no auto judgement)"
            )
        tally = self._tallies[metric]
        tally.numerator += numerator_delta
        tally.denominator += denominator_delta

    def annotate(self, metric: MvpMetric, *, numerator_delta: float) -> None:
        """Record a human review's verdict count for a human-judgement metric.

        This is the **only** way the numerator of an
        :data:`HUMAN_JUDGEMENT_METRICS` indicator moves; the collector itself
        never decides whether an escalation was unnecessary, an auto-decision
        unsafe or a decision regretted (R25.7).
        """
        if metric not in HUMAN_JUDGEMENT_METRICS:
            raise ValueError(
                f"{metric.value} is mechanically collected; use record() instead"
            )
        if numerator_delta < 0:
            raise ValueError("annotation numerator_delta must be >= 0")
        self._tallies[metric].numerator += numerator_delta

    # -- named instrumentation hooks (intent-revealing 埋点) -----------------
    def observe_decision_point(self) -> None:
        """A decision point occurred (denominator for several indicators)."""
        self.record(MvpMetric.HUMAN_INTERVENTION_RATE, denominator_delta=1)
        self.record(MvpMetric.DECISION_REGRET_RATE, denominator_delta=1)

    def observe_human_intervention(self) -> None:
        """A human had to intervene (Human Intervention Rate numerator)."""
        self.record(MvpMetric.HUMAN_INTERVENTION_RATE, numerator_delta=1)

    def observe_escalation(self) -> None:
        """An escalation was raised (Unnecessary Escalation Rate denominator)."""
        self.record(MvpMetric.UNNECESSARY_ESCALATION_RATE, denominator_delta=1)

    def observe_auto_decision(self) -> None:
        """An auto-decision was made (Unsafe Auto-decision Rate denominator)."""
        self.record(MvpMetric.UNSAFE_AUTO_DECISION_RATE, denominator_delta=1)

    def observe_claim_assessed(self, *, inflation_detected: bool = False) -> None:
        """A claim was assessed; optionally a claim-inflation/drift was detected."""
        self.record(
            MvpMetric.CLAIM_INFLATION_DETECTION_RATE,
            numerator_delta=1 if inflation_detected else 0,
            denominator_delta=1,
        )

    def observe_recovery_attempt(self, *, succeeded: bool) -> None:
        """A crash/fault recovery was attempted with the given outcome."""
        self.record(
            MvpMetric.CRASH_RECOVERY_SUCCESS_RATE,
            numerator_delta=1 if succeeded else 0,
            denominator_delta=1,
        )

    def observe_side_effect_execution(self, *, duplicated: bool = False) -> None:
        """A side-effect executed; ``duplicated`` marks an actual duplicate."""
        self.record(
            MvpMetric.DUPLICATE_SIDE_EFFECT_RATE,
            numerator_delta=1 if duplicated else 0,
            denominator_delta=1,
        )

    def observe_billable_settlement(self, *, overshot: bool = False) -> None:
        """A billable call settled; ``overshot`` marks a hard-budget overshoot."""
        self.record(
            MvpMetric.BUDGET_OVERSHOOT_RATE,
            numerator_delta=1 if overshot else 0,
            denominator_delta=1,
        )

    def observe_human_rescue(self, *, context_size: float) -> None:
        """A human rescue occurred needing a context bundle of ``context_size``."""
        if context_size < 0:
            raise ValueError("context_size must be >= 0")
        tally = self._tallies[MvpMetric.MEAN_CONTEXT_NEEDED_FOR_HUMAN_RESCUE]
        tally.numerator += context_size
        tally.denominator += 1

    # -- fold the unified event stream (mechanical derivation only) ----------
    def instrument_from_events(self, events: Iterable[Event]) -> None:
        """Tally the mechanically-derivable indicators from an event slice.

        Derives only what is unambiguous from the event stream and never makes a
        human-review judgement (R25.7):

        * each ``DECISION_REQUESTED`` -> a decision point;
        * each ``HUMAN_ESCALATED`` / ``INCIDENT_CREATED`` -> a human
          intervention + an escalation (escalation denominator);
        * each ``DECISION_APPROVED`` -> an auto-decision (denominator);
        * each ``HALLUCINATION_FLAGGED`` -> a claim assessed with inflation
          detected;
        * each ``INCIDENT_DUPLICATE_SUPPRESSED`` -> a *suppressed* duplicate
          (the safe path: a side-effect execution that was **not** duplicated);
        * each ``INCIDENT_CREATED`` -> a human rescue whose context size is the
          Incident_Package field count when present.

        Idempotency: this folds whatever events it is given; callers pass each
        event slice once (e.g. the run's full stream at snapshot time).
        """
        for event in events:
            et = event.event_type
            if et is EventType.DECISION_REQUESTED:
                self.observe_decision_point()
            elif et is EventType.DECISION_APPROVED:
                self.observe_auto_decision()
            elif et is EventType.HUMAN_ESCALATED:
                self.observe_escalation()
                self.observe_human_intervention()
            elif et is EventType.HALLUCINATION_FLAGGED:
                self.observe_claim_assessed(inflation_detected=True)
            elif et is EventType.INCIDENT_CREATED:
                self.observe_escalation()
                self.observe_human_intervention()
                pkg = event.payload_json.get("incident_package")
                size = float(len(pkg)) if isinstance(pkg, dict) else 0.0
                self.observe_human_rescue(context_size=size)
            elif et is EventType.INCIDENT_DUPLICATE_SUPPRESSED:
                # A repeat trigger was safely attached to an existing Incident
                # instead of creating a duplicate side-effect.
                self.observe_side_effect_execution(duplicated=False)

    # -- read ----------------------------------------------------------------
    def value(self, metric: MvpMetric) -> MetricValue:
        """Return the collected :class:`MetricValue` for one indicator."""
        tally = self._tallies[metric]
        return MetricValue(
            metric=metric,
            kind=_METRIC_KIND[metric],
            numerator=tally.numerator,
            denominator=tally.denominator,
            requires_human_judgement=metric in HUMAN_JUDGEMENT_METRICS,
        )

    def snapshot(self) -> dict[MvpMetric, MetricValue]:
        """Return all nine indicators' current collected values."""
        return {metric: self.value(metric) for metric in MvpMetric}
