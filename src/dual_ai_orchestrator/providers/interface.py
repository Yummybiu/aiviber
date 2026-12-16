"""Unified ``ProviderAdapter`` interface, support types and capability checks.

Spec task 10.1. This module defines the *control-plane-facing* abstraction over
model backends (Kiro CLI / OpenAI / Claude / fake). It tracks design.md
"ProviderAdapter（后端适配层）" verbatim:

    class ProviderAdapter(Protocol):
        name: str
        def capabilities(self) -> set[Capability]: ...
        def invoke(self, role, prompt, *, stateless=False) -> Completion: ...
        def health_check(self) -> ProviderHealth: ...

Design constraints honoured here:

* **No SDK imports.** The control plane depends only on this abstraction, never
  on a concrete provider SDK (R4.6 / R20.3 / R20.4). This module imports only
  the standard library and Pydantic.
* **Configuration-time capability validation.** A role declares the capability
  set it needs; if the chosen provider lacks any of them the configuration is
  rejected with an error that *names the missing capabilities* (R20.5 / R3.6).

Concrete adapters (KiroCli / OpenAI / Claude skeletons) and the controllable
fake backend are wired up in task 10.2; here we only define the contract,
support types and the deterministic capability-validation logic.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Support types
# ---------------------------------------------------------------------------


class Capability(str, Enum):
    """Provider capability tokens advertised for configuration-time validation.

    At minimum the design calls out ``STATELESS_SESSION`` (memoryless Verifier
    review, R3.5 / R9.3 / R30) and ``LONG_CONTEXT``. The remaining tokens cover
    the other capabilities the three roles may require so a role's needs can be
    expressed declaratively (R20.5 / R3.6).
    """

    STATELESS_SESSION = "STATELESS_SESSION"  # memoryless / minimal-memory session
    LONG_CONTEXT = "LONG_CONTEXT"
    TOOL_USE = "TOOL_USE"
    CODE_EXECUTION = "CODE_EXECUTION"
    STRUCTURED_OUTPUT = "STRUCTURED_OUTPUT"
    VISION = "VISION"


class Role(str, Enum):
    """The three AI roles a provider can be bound to (R20.2)."""

    EXECUTOR = "executor"
    SUPERVISOR = "supervisor"
    VERIFIER = "verifier"


class Prompt(BaseModel):
    """A unified, backend-agnostic role prompt.

    Adapters map this onto their concrete request shape (R20.2). Kept immutable
    so the same prompt object can be safely reused / logged across attempts.
    """

    model_config = ConfigDict(frozen=True)

    system: str = ""
    user: str = ""
    context: dict = Field(default_factory=dict)

    @classmethod
    def of(cls, text: str) -> "Prompt":
        """Convenience constructor from a single user string."""
        return cls(user=text)


class Completion(BaseModel):
    """The unified result of a single role invocation."""

    model_config = ConfigDict(frozen=True)

    role: Role
    text: str
    stateless: bool = False
    provider_name: str = ""
    raw: dict = Field(default_factory=dict)


class ProviderHealth(BaseModel):
    """Liveness / availability snapshot for Runtime_Governor (R20.4).

    ``available`` is the single bit Runtime_Governor needs to decide whether to
    switch to a backup provider or escalate; ``detail`` / ``latency_ms`` are
    optional diagnostics.
    """

    model_config = ConfigDict(frozen=True)

    available: bool
    detail: str = ""
    latency_ms: float | None = None


# ---------------------------------------------------------------------------
# The ProviderAdapter contract
# ---------------------------------------------------------------------------


@runtime_checkable
class ProviderAdapter(Protocol):
    """Unified backend adapter contract (design.md ProviderAdapter).

    Concrete implementations (KiroCli / OpenAI / Claude / fake) live elsewhere;
    the control plane only ever holds a reference typed as this Protocol so it
    stays independent of any single provider (R20.3 / R20.4).
    """

    name: str

    def capabilities(self) -> set[Capability]:
        """R20.5 advertise capabilities (e.g. STATELESS_SESSION, LONG_CONTEXT)."""
        ...

    def invoke(self, role: Role, prompt: Prompt, *, stateless: bool = False) -> Completion:
        """R20.2 map a unified role call onto the concrete backend.

        ``stateless=True`` requests a memoryless session for Verifier review.
        """
        ...

    def health_check(self) -> ProviderHealth:
        """Report availability for Runtime_Governor (R20.4)."""
        ...


# ---------------------------------------------------------------------------
# Capability validation (R20.5 / R3.6)
# ---------------------------------------------------------------------------

#: Default capabilities each role needs from its bound provider.
#:
#: Verifier runs in a memoryless review session (R3.5 / R9.3 / R30) so it
#: *requires* ``STATELESS_SESSION``. All three roles work over long project
#: context, hence ``LONG_CONTEXT``.
ROLE_REQUIRED_CAPABILITIES: dict[Role, frozenset[Capability]] = {
    Role.EXECUTOR: frozenset({Capability.LONG_CONTEXT}),
    Role.SUPERVISOR: frozenset({Capability.LONG_CONTEXT}),
    Role.VERIFIER: frozenset({Capability.STATELESS_SESSION, Capability.LONG_CONTEXT}),
}


class CapabilityValidationError(ValueError):
    """Raised when a provider lacks the capabilities a role requires (R20.5).

    The error message and ``missing`` attribute both name the missing
    capabilities so the rejection is actionable.
    """

    def __init__(
        self,
        *,
        role: Role,
        provider_name: str,
        missing: Iterable[Capability],
        required: Iterable[Capability],
        available: Iterable[Capability],
    ) -> None:
        self.role = role
        self.provider_name = provider_name
        self.missing: frozenset[Capability] = frozenset(missing)
        self.required: frozenset[Capability] = frozenset(required)
        self.available: frozenset[Capability] = frozenset(available)
        missing_names = ", ".join(sorted(c.value for c in self.missing))
        super().__init__(
            f"Provider '{provider_name}' cannot serve role '{role.value}': "
            f"missing capability/capabilities: {missing_names}"
        )


def required_capabilities_for(role: Role) -> frozenset[Capability]:
    """Return the capabilities ``role`` requires from a provider."""
    return ROLE_REQUIRED_CAPABILITIES[role]


def missing_capabilities(
    required: Iterable[Capability],
    available: Iterable[Capability],
) -> frozenset[Capability]:
    """Return the subset of ``required`` not present in ``available``."""
    return frozenset(required) - frozenset(available)


def validate_capabilities(
    role: Role,
    adapter: ProviderAdapter,
    *,
    required: Iterable[Capability] | None = None,
) -> None:
    """Validate that ``adapter`` can serve ``role``; raise if not (R20.5 / R3.6).

    Parameters
    ----------
    role:
        The role the provider is being bound to.
    adapter:
        The candidate provider adapter.
    required:
        Optional explicit capability set; defaults to
        :func:`required_capabilities_for` for ``role``.

    Raises
    ------
    CapabilityValidationError
        If any required capability is missing. The error names the missing
        capabilities so the configuration can be corrected.
    """
    required_caps = (
        frozenset(required) if required is not None else required_capabilities_for(role)
    )
    available = frozenset(adapter.capabilities())
    missing = required_caps - available
    if missing:
        raise CapabilityValidationError(
            role=role,
            provider_name=getattr(adapter, "name", "<unknown>"),
            missing=missing,
            required=required_caps,
            available=available,
        )


__all__ = [
    "Capability",
    "Role",
    "Prompt",
    "Completion",
    "ProviderHealth",
    "ProviderAdapter",
    "ROLE_REQUIRED_CAPABILITIES",
    "CapabilityValidationError",
    "required_capabilities_for",
    "missing_capabilities",
    "validate_capabilities",
]
