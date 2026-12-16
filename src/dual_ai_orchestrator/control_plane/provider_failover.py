"""Provider-independent failover / escalation orchestration (spec task 10.3).

This module is **pure deterministic control-plane logic**. It performs no AI
call, imports no Provider SDK, and makes no semantic judgement. It realises
design.md "决策 3：Provider 适配层抽象统一角色调用，控制平面不绑定单一后端" and
Requirements 4.6 / 20.3 / 20.4:

* the control plane (Runtime_Governor / the four Ledgers / Cost_Sentinel /
  Escalation_Gateway) only ever holds a reference typed as the
  :class:`~dual_ai_orchestrator.providers.interface.ProviderAdapter` *abstraction*
  - never a concrete provider SDK (R20.3);
* when a provider is unavailable the control plane stays alive and follows the
  deterministic ladder **primary unavailable -> finite retries -> switch to the
  next backup -> all unavailable -> escalate to Human** (R4.6 / R20.4).

The ladder is **not re-implemented here**: this coordinator delegates every
"what should we do about this unavailable provider?" decision to the existing
:class:`~dual_ai_orchestrator.control_plane.recovery_strategy.RecoveryStrategy`
(spec task 4.5), and every escalation flows through that strategy's injected
:class:`~dual_ai_orchestrator.control_plane.recovery_strategy.EscalationHook`
(the real ``Escalation_Gateway`` is spec task 8). This coordinator only owns the
*orchestration*: probing health behind the adapter abstraction, walking the
ordered provider pool, and mapping each recovery action onto "retry the same
provider / move to the next backup / escalate".

Determinism: given the same provider pool, the same health-probe results and the
same injected :class:`RecoveryStrategy`, :meth:`ProviderFailoverCoordinator.select`
always returns the same :class:`ProviderSelection`. Health probing is wrapped so
a misbehaving backend (one whose ``health_check`` raises) is treated as simply
*unavailable* and never crashes the control plane (R4.6).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Callable

from dual_ai_orchestrator.control_plane.fault_classifier import (
    FaultSignal,
    FaultType,
    classify,
)
from dual_ai_orchestrator.control_plane.recovery_strategy import (
    RecoveryAction,
    RecoveryOutcome,
    RecoveryRequest,
    RecoveryStrategy,
)
from dual_ai_orchestrator.providers.interface import (
    ProviderAdapter,
    ProviderHealth,
    Role,
)

__all__ = [
    "safe_health_check",
    "ProviderPool",
    "ProviderProbe",
    "SelectionStatus",
    "ProviderSelection",
    "HealthChecker",
    "ProviderFailoverCoordinator",
]

#: A health-probe boundary: maps an adapter to its availability snapshot. The
#: default (:func:`safe_health_check`) calls ``adapter.health_check()`` and
#: never propagates an exception, so a flaky backend cannot crash the control
#: plane (R4.6). Injectable so tests can drive deterministic outage scenarios.
HealthChecker = Callable[[ProviderAdapter], ProviderHealth]


def safe_health_check(adapter: ProviderAdapter) -> ProviderHealth:
    """Probe ``adapter`` availability without ever crashing the control plane.

    Calls the adapter's ``health_check`` behind the :class:`ProviderAdapter`
    abstraction (never a provider SDK). Any exception is swallowed and reported
    as ``available=False`` so a misbehaving backend degrades to "unavailable"
    rather than taking down the deterministic control plane (R4.6 / R20.3).
    """
    try:
        health = adapter.health_check()
    except Exception as exc:  # noqa: BLE001 - never let a backend crash control plane
        return ProviderHealth(available=False, detail=f"health_check failed: {exc}")
    if not isinstance(health, ProviderHealth):  # defensive: tolerate odd adapters
        return ProviderHealth(available=False, detail="invalid health_check result")
    return health


@dataclass(frozen=True, slots=True)
class ProviderPool:
    """An ordered set of provider references bound to one role (primary first).

    Holds only the :class:`ProviderAdapter` *abstraction* - never a provider SDK
    (R20.3). ``providers[0]`` is the primary; the rest are ordered backups tried
    in sequence when those ahead of them are unavailable (R20.4). The pool can
    be empty (every "backup" is already gone), in which case selection escalates
    immediately.
    """

    role: Role
    providers: tuple[ProviderAdapter, ...] = ()

    @classmethod
    def of(cls, role: Role, *providers: ProviderAdapter) -> "ProviderPool":
        """Build a pool from ``role`` and an ordered, primary-first provider list."""
        return cls(role=role, providers=tuple(providers))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(getattr(p, "name", "<unknown>") for p in self.providers)

    @property
    def escalation_key(self) -> str:
        """Stable dependency key for the "all backups unavailable" escalation."""
        return f"role:{self.role.value}"


@dataclass(frozen=True, slots=True)
class ProviderProbe:
    """One recorded availability probe against a provider during selection.

    ``attempt`` is ``0`` for the initial probe of a provider and ``>= 1`` for
    each retry probe issued while the recovery strategy was still retrying it.
    """

    provider_name: str
    available: bool
    attempt: int
    detail: str = ""


class SelectionStatus(str, Enum):
    """The terminal outcome of a failover selection."""

    #: A usable provider was found (the primary, or a backup after switching).
    SELECTED = "selected"
    #: No provider in the pool was usable; the control plane escalated to Human.
    ESCALATED = "escalated"


@dataclass(frozen=True, slots=True)
class ProviderSelection:
    """The deterministic result of a failover selection (R4.6 / R20.4).

    Attributes
    ----------
    status:
        :attr:`SelectionStatus.SELECTED` when a usable provider was found,
        :attr:`SelectionStatus.ESCALATED` when every provider was unavailable
        and the control plane escalated to a Human.
    role:
        The role the selection was made for.
    provider:
        The chosen :class:`ProviderAdapter` (the abstraction only), or ``None``
        when the selection escalated.
    provider_name:
        Name of the chosen provider, or ``""`` when escalated.
    switched:
        ``True`` when a *backup* was chosen because the primary was unavailable
        (R20.4). ``False`` when the primary itself was used.
    recovered_after_retry:
        ``True`` when the chosen provider was initially unavailable but became
        available within its finite retry budget (so no switch was needed).
    retries_used:
        Total number of retry probes issued across all providers before the
        terminal outcome (the "finite retries" of the ladder).
    probes:
        Every availability probe issued, in order - a full deterministic audit
        trail of what the control plane observed.
    escalation_ref:
        The opaque escalation reference returned by the recovery strategy's
        escalation hook when ``status`` is :attr:`SelectionStatus.ESCALATED`.
    reason:
        Human-readable explanation of the terminal outcome.
    recovery_outcome:
        The final :class:`RecoveryOutcome` produced by the recovery strategy
        (the escalation outcome when escalated, else the last action observed).
    """

    status: SelectionStatus
    role: Role
    provider: ProviderAdapter | None
    provider_name: str
    switched: bool
    recovered_after_retry: bool
    retries_used: int
    probes: tuple[ProviderProbe, ...]
    escalation_ref: str | None
    reason: str
    recovery_outcome: RecoveryOutcome | None = None

    @property
    def selected(self) -> bool:
        return self.status is SelectionStatus.SELECTED

    @property
    def escalated(self) -> bool:
        return self.status is SelectionStatus.ESCALATED


# Recovery actions that mean "stop retrying this provider and move on to the
# next backup": the strategy switched models, opened the circuit, or signalled a
# degrade. All of them deterministically advance the failover ladder.
_ADVANCE_ACTIONS: frozenset[RecoveryAction] = frozenset(
    {
        RecoveryAction.SWITCH_BACKUP_MODEL,
        RecoveryAction.OPEN_CIRCUIT,
        RecoveryAction.DEGRADE,
    }
)


class ProviderFailoverCoordinator:
    """Deterministic provider failover/escalation orchestrator (spec task 10.3).

    Walks an ordered :class:`ProviderPool` and returns the first usable provider,
    following the ladder **primary unavailable -> finite retries -> switch to the
    next backup -> all unavailable -> escalate** (R4.6 / R20.4). Every recovery
    decision is delegated to the injected
    :class:`~dual_ai_orchestrator.control_plane.recovery_strategy.RecoveryStrategy`
    (task 4.5) and every escalation flows through that strategy's escalation hook
    (task 8) - this coordinator re-implements neither.

    It holds only the :class:`ProviderAdapter` abstraction and probes health
    through :func:`safe_health_check`, so it never imports a provider SDK and a
    failing backend can never crash it (R20.3).
    """

    def __init__(
        self,
        recovery_strategy: RecoveryStrategy,
        *,
        health_checker: HealthChecker | None = None,
    ) -> None:
        self._recovery = recovery_strategy
        self._health_checker = health_checker or safe_health_check

    def select(
        self,
        task_id: str,
        pool: ProviderPool,
        *,
        now: datetime | None = None,
    ) -> ProviderSelection:
        """Select a usable provider for ``pool`` or escalate (deterministic).

        For each provider, primary first:

        1. Probe its health behind the adapter abstraction. If available, select
           it (a backup selection sets ``switched=True``).
        2. If unavailable, ask the recovery strategy what to do. While it returns
           ``RETRY_WITH_BACKOFF`` the same provider is re-probed (it may have
           recovered within its finite budget); when it returns a switch/open/
           degrade action the ladder advances to the next backup; an
           ``ESCALATE`` ends selection immediately.
        3. When the pool is exhausted, raise an ``ALL_BACKUPS_UNAVAILABLE`` (L3)
           fault so the recovery strategy escalates through its hook - the
           control plane stays available and hands off to a Human.
        """
        probes: list[ProviderProbe] = []
        retries_used = 0
        last_outcome: RecoveryOutcome | None = None

        for index, adapter in enumerate(pool.providers):
            name = getattr(adapter, "name", f"provider-{index}")
            is_primary = index == 0

            health = self._health_checker(adapter)
            probes.append(
                ProviderProbe(
                    provider_name=name,
                    available=health.available,
                    attempt=0,
                    detail=health.detail,
                )
            )
            if health.available:
                # A healthy provider closes any prior failure bookkeeping for it.
                self._recovery.record_success(name, now=now)
                return self._selected(
                    pool,
                    adapter,
                    switched=not is_primary,
                    recovered_after_retry=False,
                    retries_used=retries_used,
                    probes=probes,
                    reason=(
                        f"primary provider {name!r} available"
                        if is_primary
                        else f"switched to backup provider {name!r} (primary unavailable)"
                    ),
                )

            # Provider unavailable: drive the finite-retry-then-switch ladder via
            # the recovery strategy (R20.4 / R13.5). This loop is bounded by the
            # strategy's finite retry budget.
            recovered, retries_used, last_outcome = self._retry_then_switch(
                task_id, adapter, name, retries_used, probes, now=now
            )
            if recovered:
                self._recovery.record_success(name, now=now)
                return self._selected(
                    pool,
                    adapter,
                    switched=not is_primary,
                    recovered_after_retry=True,
                    retries_used=retries_used,
                    probes=probes,
                    reason=f"provider {name!r} recovered within its finite retry budget",
                    recovery_outcome=last_outcome,
                )
            if last_outcome is not None and last_outcome.action is RecoveryAction.ESCALATE:
                # The strategy escalated mid-ladder (e.g. budget-driven L3).
                return self._escalated_from(pool, probes, retries_used, last_outcome)
            # Otherwise the strategy told us to switch: continue to the next backup.

        # Pool exhausted: no provider was usable. Escalate via the recovery
        # strategy's hook using an ALL_BACKUPS_UNAVAILABLE (L3) fault (R20.4).
        return self._escalate_all_unavailable(task_id, pool, probes, retries_used, now=now)

    # -- internals ------------------------------------------------------------
    def _retry_then_switch(
        self,
        task_id: str,
        adapter: ProviderAdapter,
        name: str,
        retries_used: int,
        probes: list[ProviderProbe],
        *,
        now: datetime | None,
    ) -> tuple[bool, int, RecoveryOutcome]:
        """Retry one unavailable provider up to its budget, then signal a switch.

        Returns ``(recovered, retries_used, last_outcome)``. ``recovered`` is
        ``True`` if a retry probe found the provider available again. The loop
        terminates because the recovery strategy's retry budget is finite.
        """
        # Hard safety bound (the strategy already guarantees termination): never
        # loop more than the configured retry budget plus a small margin.
        max_iterations = self._recovery.max_retries + 2
        outcome: RecoveryOutcome | None = None
        for _ in range(max_iterations + 1):
            outcome = self._recovery.decide(
                self._unavailable_request(task_id, name), now=now
            )
            if outcome.action is RecoveryAction.RETRY_WITH_BACKOFF:
                retries_used += 1
                health = self._health_checker(adapter)
                probes.append(
                    ProviderProbe(
                        provider_name=name,
                        available=health.available,
                        attempt=outcome.attempt,
                        detail=health.detail,
                    )
                )
                if health.available:
                    return True, retries_used, outcome
                continue
            # SWITCH_BACKUP_MODEL / OPEN_CIRCUIT / DEGRADE / ESCALATE: stop here.
            return False, retries_used, outcome
        # Defensive: budget exhausted without a terminal action (should not
        # happen given the strategy's finite budget).
        assert outcome is not None  # nosec - loop runs at least once
        return False, retries_used, outcome

    def _unavailable_request(self, task_id: str, dependency_key: str) -> RecoveryRequest:
        signal = FaultSignal(
            fault_type=FaultType.PROVIDER_UNAVAILABLE,
            cause=f"provider {dependency_key!r} unavailable",
        )
        return RecoveryRequest(
            task_id=task_id,
            classification=classify(signal),
            dependency_key=dependency_key,
        )

    def _escalate_all_unavailable(
        self,
        task_id: str,
        pool: ProviderPool,
        probes: list[ProviderProbe],
        retries_used: int,
        *,
        now: datetime | None,
    ) -> ProviderSelection:
        signal = FaultSignal(
            fault_type=FaultType.ALL_BACKUPS_UNAVAILABLE,
            cause=(
                f"all providers for role {pool.role.value!r} unavailable: "
                f"{', '.join(pool.names) or '(empty pool)'}"
            ),
        )
        request = RecoveryRequest(
            task_id=task_id,
            classification=classify(signal),
            dependency_key=pool.escalation_key,
        )
        outcome = self._recovery.decide(request, now=now)
        return self._escalated_from(pool, probes, retries_used, outcome)

    def _escalated_from(
        self,
        pool: ProviderPool,
        probes: list[ProviderProbe],
        retries_used: int,
        outcome: RecoveryOutcome,
    ) -> ProviderSelection:
        return ProviderSelection(
            status=SelectionStatus.ESCALATED,
            role=pool.role,
            provider=None,
            provider_name="",
            switched=False,
            recovered_after_retry=False,
            retries_used=retries_used,
            probes=tuple(probes),
            escalation_ref=outcome.escalation_ref,
            reason=outcome.reason,
            recovery_outcome=outcome,
        )

    def _selected(
        self,
        pool: ProviderPool,
        adapter: ProviderAdapter,
        *,
        switched: bool,
        recovered_after_retry: bool,
        retries_used: int,
        probes: list[ProviderProbe],
        reason: str,
        recovery_outcome: RecoveryOutcome | None = None,
    ) -> ProviderSelection:
        return ProviderSelection(
            status=SelectionStatus.SELECTED,
            role=pool.role,
            provider=adapter,
            provider_name=getattr(adapter, "name", "<unknown>"),
            switched=switched,
            recovered_after_retry=recovered_after_retry,
            retries_used=retries_used,
            probes=tuple(probes),
            escalation_ref=None,
            reason=reason,
            recovery_outcome=recovery_outcome,
        )
