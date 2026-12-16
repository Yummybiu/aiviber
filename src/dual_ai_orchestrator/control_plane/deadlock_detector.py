"""Cognitive Deadlock Detector (spec task 18.1, Req 18).

This module is **pure deterministic control-plane logic**: it performs no AI
call, imports no Provider SDK and makes no semantic model judgement. The
"similar text" feature (R18.1) is decided by a deterministic textual metric
(normalised token sets + Jaccard overlap / normalised-hash equality), never by
prompting a model.

Responsibilities (Req 18):

* :meth:`DeadlockDetector.scan` - monitor the six R18.1 deadlock features over a
  trailing window of per-cycle observations and, when any is present, mark the
  situation as ``EPISTEMIC_DEADLOCK`` by returning a :class:`DeadlockSignal`
  (R18.2). The six features:

  1. ``NO_NEW_OUTPUT``            - consecutive rounds add no Artifact / Ledger entry;
  2. ``REPEATED_TEXT``           - Executor and/or Supervisor repeat similar text;
  3. ``NO_NEW_EVIDENCE``         - Decision_Request carries no new evidence;
  4. ``STATE_THRASHING``         - the task bounces between RUNNING and PENDING;
  5. ``OPTION_OSCILLATION``      - Executor/Supervisor swing between two options;
  6. ``TOKEN_GROWTH_NO_PROGRESS``- tokens keep growing while the Artifact is unchanged.

* :meth:`DeadlockDetector.break_deadlock` - record the deadlock trigger to the
  Incident_Ledger **and** Decision_Ledger (R18.5), then force a break with the
  ordered R18.3 strategies (switch Supervisor to a Verifier re-review, clear
  partial context and rebuild from the Project_Constitution + Ledger, a limited
  tie-breaker, or compress the dispute into one binary question for the User).
  When every strategy fails to resolve it, escalate the dispute - as a binary
  choice - through the existing :class:`EscalationGateway` with
  ``escalation_category`` ``EPISTEMIC_DEADLOCK`` / ``NONCONVERGENCE``, which
  deduplicates per the R16.7 invariant (R18.4 / R18.6). When a strategy resolves
  it, record the release to both ledgers (R18.5).

The strategy *execution* (actually re-running the Verifier, rebuilding context,
etc.) belongs to the cognitive plane / orchestrator; this deterministic
component decides the ordered plan, records the lifecycle to the unified event
stream and routes the escalation. The caller therefore reports, per attempted
strategy, whether the deadlock cleared (:class:`BreakAttempt.resolved`).

It reuses the append-only
:class:`~dual_ai_orchestrator.persistence.event_store.EventStore` and the
deduplicating
:class:`~dual_ai_orchestrator.control_plane.escalation_gateway.EscalationGateway`
across an interface boundary; it does not re-implement task 8.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Sequence

from dual_ai_orchestrator.common.models import (
    CheckpointRef,
    Event,
    EventType,
    TaskState,
)
from dual_ai_orchestrator.control_plane.escalation_gateway import (
    EscalationCategory,
    EscalationContext,
    EscalationGateway,
    EscalationOutcome,
    IncidentOptionSet,
)
from dual_ai_orchestrator.persistence.event_store import EventStore

__all__ = [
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


class DeadlockFeature(str, Enum):
    """The six R18.1 deadlock features the detector monitors."""

    NO_NEW_OUTPUT = "NO_NEW_OUTPUT"  # no new Artifact / Ledger entry
    REPEATED_TEXT = "REPEATED_TEXT"  # Executor/Supervisor repeat similar text
    NO_NEW_EVIDENCE = "NO_NEW_EVIDENCE"  # Decision_Request lacks new evidence
    STATE_THRASHING = "STATE_THRASHING"  # RUNNING <-> PENDING ping-pong
    OPTION_OSCILLATION = "OPTION_OSCILLATION"  # swing between two options
    TOKEN_GROWTH_NO_PROGRESS = "TOKEN_GROWTH_NO_PROGRESS"  # tokens up, artifact same


class BreakStrategy(str, Enum):
    """The four R18.3 deadlock-breaking strategies, in default plan order."""

    SWITCH_SUPERVISOR_TO_VERIFIER = "SWITCH_SUPERVISOR_TO_VERIFIER"
    CONTEXT_REBUILD = "CONTEXT_REBUILD"  # clear partial ctx, rebuild from constitution+ledger
    TIE_BREAKER = "TIE_BREAKER"  # introduce a limited tie-breaker
    COMPRESS_TO_BINARY_QUESTION = "COMPRESS_TO_BINARY_QUESTION"  # one A/B question for User


#: Default ordered R18.3 break plan (least → most intrusive).
DEFAULT_BREAK_PLAN: tuple[BreakStrategy, ...] = (
    BreakStrategy.SWITCH_SUPERVISOR_TO_VERIFIER,
    BreakStrategy.CONTEXT_REBUILD,
    BreakStrategy.TIE_BREAKER,
    BreakStrategy.COMPRESS_TO_BINARY_QUESTION,
)

#: Default trailing-window size (number of cycles) considered by :meth:`scan`.
DEFAULT_WINDOW: int = 3

#: Default Jaccard similarity at/above which two texts count as "similar".
DEFAULT_SIMILARITY_THRESHOLD: float = 0.8

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_tokens(text: str) -> frozenset[str]:
    """Deterministically normalise ``text`` into a set of lowercase word tokens.

    Lowercases, extracts Unicode word tokens and de-duplicates them. This is the
    deterministic basis for "similar text" detection (R18.1) - no model is
    consulted.
    """
    return frozenset(_WORD_RE.findall(text.lower()))


def text_similarity(a: str, b: str) -> float:
    """Return the Jaccard similarity of the word-token sets of ``a`` and ``b``.

    Deterministic and symmetric, in ``[0.0, 1.0]``. Two empty texts are treated
    as identical (``1.0``); one empty and one non-empty as disjoint (``0.0``).
    """
    ta, tb = normalize_tokens(a), normalize_tokens(b)
    if not ta and not tb:
        return 1.0
    union = ta | tb
    if not union:
        return 1.0
    return len(ta & tb) / len(union)


@dataclass(frozen=True)
class CycleObservation:
    """A deterministic snapshot of one work cycle, fed to :meth:`scan`.

    All counters are *cumulative* (monotonic) totals as of this cycle, so the
    detector decides "no new X" by comparing consecutive snapshots.

    Attributes
    ----------
    seq:
        Cycle sequence number (non-negative).
    artifact_count / ledger_entry_count:
        Cumulative number of Artifacts / Ledger entries produced so far.
    executor_text / supervisor_text:
        The Executor's and Supervisor's textual output this cycle (used for the
        deterministic repeated-text metric; never sent to a model).
    evidence_refs:
        The set of evidence references backing the cycle's Decision_Request.
    task_state:
        The task's :class:`TaskState` at this cycle.
    chosen_option:
        Identifier of the option the round converged on (``None`` if none).
    token_count:
        Cumulative tokens consumed so far.
    """

    seq: int
    artifact_count: int = 0
    ledger_entry_count: int = 0
    executor_text: str = ""
    supervisor_text: str = ""
    evidence_refs: tuple[str, ...] = ()
    task_state: TaskState = TaskState.RUNNING
    chosen_option: str | None = None
    token_count: int = 0


@dataclass(frozen=True)
class DeadlockSignal:
    """The outcome of a :meth:`scan`: an identified Epistemic_Deadlock (R18.2).

    Attributes
    ----------
    features:
        The non-empty, de-duplicated tuple of detected R18.1 features.
    window:
        The size of the trailing window the features were detected over.
    topic_id:
        Identifier of the disputed decision / topic (the ``cause_signature``
        used when escalating, per the design's escalation_key table).
    first_seq / last_seq:
        Sequence numbers bounding the window that triggered the signal.
    """

    features: tuple[DeadlockFeature, ...]
    window: int
    topic_id: str
    first_seq: int
    last_seq: int

    @property
    def detected(self) -> bool:
        return bool(self.features)


@dataclass(frozen=True)
class BreakAttempt:
    """One applied R18.3 break strategy and whether it cleared the deadlock.

    The strategy is *executed* by the cognitive plane / orchestrator; the caller
    reports back, deterministically, whether the deadlock resolved after it.
    """

    strategy: BreakStrategy
    resolved: bool


@dataclass(frozen=True)
class BreakOutcome:
    """Result of :meth:`break_deadlock`.

    Attributes
    ----------
    resolved:
        ``True`` when one of the break strategies cleared the deadlock (R18.3).
    escalated:
        ``True`` when no strategy resolved it and the dispute was escalated to a
        Human as a binary choice (R18.4).
    resolving_strategy:
        The first strategy that resolved the deadlock, or ``None``.
    attempts:
        The strategies actually attempted, in order, up to (and including) the
        resolving one.
    trigger_event:
        The ``DEADLOCK_DETECTED`` event recorded to both ledgers (R18.5).
    resolution_event:
        The ``DEADLOCK_RESOLVED`` event recorded to both ledgers when resolved
        (R18.5), else ``None``.
    escalation_outcome:
        The deduplicated :class:`EscalationOutcome` when escalated (R18.4 /
        R18.6), else ``None``.
    """

    resolved: bool
    escalated: bool
    resolving_strategy: BreakStrategy | None
    attempts: tuple[BreakAttempt, ...]
    trigger_event: Event
    resolution_event: Event | None = None
    escalation_outcome: EscalationOutcome | None = None


class DeadlockDetector:
    """Detects and breaks cognitive (epistemic) deadlocks (Req 18).

    Deterministic control-plane component over the append-only
    :class:`EventStore` and the deduplicating :class:`EscalationGateway`.
    Performs no AI call and imports no Provider SDK.
    """

    def __init__(
        self,
        event_store: EventStore,
        *,
        gateway: EscalationGateway | None = None,
        window: int = DEFAULT_WINDOW,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        actor_id: str = "deadlock_detector",
    ) -> None:
        if window < 2:
            raise ValueError("window must be >= 2 to compare consecutive cycles")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [0.0, 1.0]")
        self.event_store = event_store
        self.gateway = gateway
        self.window = window
        self.similarity_threshold = similarity_threshold
        self.actor_id = actor_id

    # -- R18.1 / R18.2: detection -------------------------------------------
    def scan(
        self,
        observations: Sequence[CycleObservation],
        *,
        topic_id: str,
        window: int | None = None,
    ) -> DeadlockSignal | None:
        """Monitor the six R18.1 features over the trailing window (R18.1/R18.2).

        Returns a :class:`DeadlockSignal` listing every detected feature when at
        least one is present, else ``None``. Needs at least ``window``
        observations; with fewer it returns ``None`` (not enough history to
        conclude a deadlock). ``observations`` are taken in the order given and
        only the last ``window`` are considered.
        """
        win = self.window if window is None else window
        if win < 2:
            raise ValueError("window must be >= 2 to compare consecutive cycles")
        if len(observations) < win:
            return None

        recent = list(observations[-win:])
        features: list[DeadlockFeature] = []

        if self._no_new_output(recent):
            features.append(DeadlockFeature.NO_NEW_OUTPUT)
        if self._repeated_text(recent):
            features.append(DeadlockFeature.REPEATED_TEXT)
        if self._no_new_evidence(recent):
            features.append(DeadlockFeature.NO_NEW_EVIDENCE)
        if self._state_thrashing(recent):
            features.append(DeadlockFeature.STATE_THRASHING)
        if self._option_oscillation(recent):
            features.append(DeadlockFeature.OPTION_OSCILLATION)
        if self._token_growth_no_progress(recent):
            features.append(DeadlockFeature.TOKEN_GROWTH_NO_PROGRESS)

        if not features:
            return None
        return DeadlockSignal(
            features=tuple(features),
            window=win,
            topic_id=topic_id,
            first_seq=recent[0].seq,
            last_seq=recent[-1].seq,
        )

    # -- individual feature predicates --------------------------------------
    @staticmethod
    def _no_new_output(recent: list[CycleObservation]) -> bool:
        """R18.1 (1): no new Artifact and no new Ledger entry across the window."""
        artifacts = {o.artifact_count for o in recent}
        ledgers = {o.ledger_entry_count for o in recent}
        return len(artifacts) == 1 and len(ledgers) == 1

    def _repeated_text(self, recent: list[CycleObservation]) -> bool:
        """R18.1 (2): a role repeats similar text across every consecutive cycle."""
        return self._all_consecutive_similar(
            [o.executor_text for o in recent]
        ) or self._all_consecutive_similar([o.supervisor_text for o in recent])

    def _all_consecutive_similar(self, texts: list[str]) -> bool:
        if len(texts) < 2:
            return False
        # Treat an all-blank sequence as "no text" rather than "repeated text".
        if all(not normalize_tokens(t) for t in texts):
            return False
        return all(
            text_similarity(texts[i], texts[i + 1]) >= self.similarity_threshold
            for i in range(len(texts) - 1)
        )

    @staticmethod
    def _no_new_evidence(recent: list[CycleObservation]) -> bool:
        """R18.1 (3): the Decision_Request evidence set never grows in the window."""
        first = set(recent[0].evidence_refs)
        # No new evidence reference is introduced in any later cycle.
        return all(set(o.evidence_refs) <= first for o in recent[1:])

    @staticmethod
    def _state_thrashing(recent: list[CycleObservation]) -> bool:
        """R18.1 (4): >=2 RUNNING<->PENDING toggles within the window."""
        thrash_pair = {TaskState.RUNNING, TaskState.PENDING}
        toggles = 0
        for a, b in zip(recent, recent[1:]):
            if a.task_state != b.task_state and {a.task_state, b.task_state} == thrash_pair:
                toggles += 1
        return toggles >= 2

    @staticmethod
    def _option_oscillation(recent: list[CycleObservation]) -> bool:
        """R18.1 (5): swing between exactly two options with >=2 switches."""
        options = [o.chosen_option for o in recent if o.chosen_option is not None]
        if len(options) < 3:
            return False
        if len(set(options)) != 2:
            return False
        switches = sum(1 for a, b in zip(options, options[1:]) if a != b)
        return switches >= 2

    @staticmethod
    def _token_growth_no_progress(recent: list[CycleObservation]) -> bool:
        """R18.1 (6): tokens strictly increase while the Artifact count is unchanged."""
        artifacts = {o.artifact_count for o in recent}
        if len(artifacts) != 1:
            return False
        return all(a.token_count < b.token_count for a, b in zip(recent, recent[1:]))

    # -- R18.3 / R18.4 / R18.5: breaking ------------------------------------
    def break_deadlock(
        self,
        signal: DeadlockSignal,
        *,
        project_id: str,
        task_id: str,
        session_id: str,
        safe_resume_point: CheckpointRef,
        attempts: Sequence[BreakAttempt] | None = None,
        escalation_category: EscalationCategory = EscalationCategory.EPISTEMIC_DEADLOCK,
        binary_question: str | None = None,
        constitution_version: int = 1,
        created_at: datetime | None = None,
    ) -> BreakOutcome:
        """Record the trigger, force a break, and escalate if unresolved (R18.3-18.6).

        Sequence:

        1. Record the deadlock trigger (``DEADLOCK_DETECTED``) to the unified
           event stream so it projects into **both** the Incident_Ledger and the
           Decision_Ledger (R18.5).
        2. Apply the R18.3 break strategies in order. ``attempts`` reports, per
           strategy, whether the deadlock cleared after it (the strategy itself
           is executed by the cognitive plane). When omitted, the default plan
           is taken with no strategy resolving (so the path escalates) - callers
           that can resolve a deadlock pass explicit attempts.
        3. On the first resolving strategy, record the release
           (``DEADLOCK_RESOLVED``) to both ledgers (R18.5) and return.
        4. If no strategy resolves, escalate the dispute as a binary choice
           through the deduplicating :class:`EscalationGateway`
           (``escalation_category`` ``EPISTEMIC_DEADLOCK`` / ``NONCONVERGENCE``,
           ``cause_signature`` = ``signal.topic_id``), which enforces the R16.7
           at-most-one-unresolved-Incident invariant (R18.4 / R18.6).

        Requires a :class:`EscalationGateway` to have been supplied when the
        path may escalate; raises :class:`ValueError` otherwise.
        """
        ts = created_at or datetime.now(timezone.utc)
        plan = (
            list(attempts)
            if attempts is not None
            else [BreakAttempt(s, resolved=False) for s in DEFAULT_BREAK_PLAN]
        )
        correlation_id = self._correlation_id(project_id, session_id, signal.topic_id)

        trigger_event = self._record_lifecycle(
            EventType.DEADLOCK_DETECTED,
            project_id=project_id,
            task_id=task_id,
            session_id=session_id,
            signal=signal,
            correlation_id=correlation_id,
            constitution_version=constitution_version,
            created_at=ts,
            extra={"break_plan": [a.strategy.value for a in plan]},
        )

        applied: list[BreakAttempt] = []
        for attempt in plan:
            applied.append(attempt)
            if attempt.resolved:
                resolution_event = self._record_lifecycle(
                    EventType.DEADLOCK_RESOLVED,
                    project_id=project_id,
                    task_id=task_id,
                    session_id=session_id,
                    signal=signal,
                    correlation_id=correlation_id,
                    constitution_version=constitution_version,
                    created_at=ts,
                    causation_id=trigger_event.event_id,
                    extra={
                        "resolving_strategy": attempt.strategy.value,
                        "strategies_attempted": [a.strategy.value for a in applied],
                    },
                )
                return BreakOutcome(
                    resolved=True,
                    escalated=False,
                    resolving_strategy=attempt.strategy,
                    attempts=tuple(applied),
                    trigger_event=trigger_event,
                    resolution_event=resolution_event,
                )

        # R18.4: no strategy resolved it -> escalate the dispute as a binary
        # choice through the deduplicating gateway (R18.6).
        escalation_outcome = self._escalate(
            project_id=project_id,
            task_id=task_id,
            session_id=session_id,
            signal=signal,
            safe_resume_point=safe_resume_point,
            escalation_category=escalation_category,
            binary_question=binary_question,
            correlation_id=correlation_id,
            constitution_version=constitution_version,
            created_at=ts,
        )
        return BreakOutcome(
            resolved=False,
            escalated=True,
            resolving_strategy=None,
            attempts=tuple(applied),
            trigger_event=trigger_event,
            escalation_outcome=escalation_outcome,
        )

    # -- internals -----------------------------------------------------------
    @staticmethod
    def _correlation_id(project_id: str, session_id: str, topic_id: str) -> str:
        return f"deadlock:{project_id}:{session_id}:{topic_id}"

    def _record_lifecycle(
        self,
        event_type: EventType,
        *,
        project_id: str,
        task_id: str,
        session_id: str,
        signal: DeadlockSignal,
        correlation_id: str,
        constitution_version: int,
        created_at: datetime,
        causation_id: str | None = None,
        extra: dict | None = None,
    ) -> Event:
        """Append a deadlock-lifecycle event (projects to both ledgers, R18.5)."""
        payload: dict = {
            "session_id": session_id,
            "topic_id": signal.topic_id,
            "features": [f.value for f in signal.features],
            "window": signal.window,
            "first_seq": signal.first_seq,
            "last_seq": signal.last_seq,
            "epistemic_deadlock": True,
        }
        if extra:
            payload.update(extra)
        event = Event(
            event_id=uuid.uuid4().hex,
            project_id=project_id,
            task_id=task_id,
            event_type=event_type,
            payload_json=payload,
            created_at=created_at,
            actor_type="control_plane",
            actor_id=self.actor_id,
            constitution_version=constitution_version,
            correlation_id=correlation_id,
            causation_id=causation_id,
        )
        return self.event_store.append(event)

    def _escalate(
        self,
        *,
        project_id: str,
        task_id: str,
        session_id: str,
        signal: DeadlockSignal,
        safe_resume_point: CheckpointRef,
        escalation_category: EscalationCategory,
        binary_question: str | None,
        correlation_id: str,
        constitution_version: int,
        created_at: datetime,
    ) -> EscalationOutcome:
        if self.gateway is None:
            raise ValueError(
                "an EscalationGateway is required to escalate an unbroken "
                "deadlock (R18.4); pass gateway= to DeadlockDetector"
            )
        if escalation_category not in (
            EscalationCategory.EPISTEMIC_DEADLOCK,
            EscalationCategory.NONCONVERGENCE,
        ):
            raise ValueError(
                "deadlock escalation_category must be EPISTEMIC_DEADLOCK or "
                "NONCONVERGENCE (R18.6)"
            )
        question = binary_question or (
            f"Deadlock on '{signal.topic_id}': which option should we commit to?"
        )
        feature_list = ", ".join(f.value for f in signal.features)
        ctx = EscalationContext(
            project_id=project_id,
            task_id=task_id,
            failure_category=escalation_category.value,
            what_happened=(
                f"Epistemic deadlock on '{signal.topic_id}'; detected features: "
                f"{feature_list}"
            ),
            what_completed=(
                f"cycles {signal.first_seq}-{signal.last_seq} produced no "
                "convergent progress"
            ),
            irreversible_occurred=False,
            system_status="EPISTEMIC_DEADLOCK: break strategies exhausted",
            suggested_human_action=question,
            safe_resume_point=safe_resume_point,
            option_set=IncidentOptionSet.MVP,
            constitution_version=constitution_version,
            correlation_id=correlation_id,
            escalation_category=escalation_category,
            # design escalation_key table: cause_signature = disputed topic id.
            cause_signature=signal.topic_id,
            current_task_state=TaskState.RUNNING,
        )
        return self.gateway.escalate_deduplicated(ctx, created_at=created_at)
