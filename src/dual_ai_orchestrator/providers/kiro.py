"""Kiro CLI provider adapter skeleton (task 10.2, R20.1 / R20.2).

Implements the :class:`~dual_ai_orchestrator.providers.interface.ProviderAdapter`
Protocol so a role can be bound to the Kiro CLI backend and pass
configuration-time capability validation (R20.5). The real CLI transport is not
wired here — :meth:`invoke` raises :class:`ProviderNotWiredError`.

No SDK / CLI dependency is imported at module load time. ``health_check`` probes
for the ``kiro`` executable on ``PATH`` without invoking it, and any real
subprocess/SDK use is deferred to inside :meth:`invoke` (R4.6 / R20.3 / R20.4).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field

from dual_ai_orchestrator.providers._skeleton import ProviderNotWiredError
from dual_ai_orchestrator.providers.interface import (
    Capability,
    Completion,
    ProviderHealth,
    Prompt,
    Role,
)

#: The CLI executable the wired implementation would shell out to.
KIRO_CLI_EXECUTABLE = "kiro"

#: Default capabilities advertised by the Kiro CLI backend (skeleton defaults).
DEFAULT_KIRO_CAPABILITIES: frozenset[Capability] = frozenset(
    {
        Capability.LONG_CONTEXT,
        Capability.STATELESS_SESSION,
        Capability.TOOL_USE,
        Capability.CODE_EXECUTION,
        Capability.STRUCTURED_OUTPUT,
    }
)


@dataclass
class KiroCliAdapter:
    """Skeleton adapter binding a role to the Kiro CLI backend (R20.1)."""

    name: str = "kiro-cli"
    provided_capabilities: frozenset[Capability] = field(
        default_factory=lambda: DEFAULT_KIRO_CAPABILITIES
    )

    def capabilities(self) -> set[Capability]:
        """R20.5 advertised capabilities for configuration-time validation."""
        return set(self.provided_capabilities)

    def invoke(
        self,
        role: Role | str,
        prompt: Prompt | str,
        *,
        stateless: bool = False,
    ) -> Completion:
        """R20.2 map a unified role call onto the Kiro CLI (not yet wired).

        The real implementation would shell out to the ``kiro`` CLI here; the
        subprocess/SDK import stays inside this method so importing the adapter
        never requires the CLI to be present.
        """
        raise ProviderNotWiredError(
            f"{self.name}: real Kiro CLI transport is not wired (task 10.2 skeleton)"
        )

    def health_check(self) -> ProviderHealth:
        """R20.4 report availability by probing for the ``kiro`` executable.

        Detection is best-effort and never executes the CLI; it only checks
        ``PATH``. The detail records that this is a skeleton so Runtime_Governor
        treats it accordingly.
        """
        present = shutil.which(KIRO_CLI_EXECUTABLE) is not None
        return ProviderHealth(
            available=present,
            detail=(
                "kiro CLI detected on PATH (skeleton: invoke not wired)"
                if present
                else "kiro CLI not found on PATH"
            ),
        )
