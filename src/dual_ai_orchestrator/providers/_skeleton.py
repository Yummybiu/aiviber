"""Shared helpers for concrete provider adapter skeletons (task 10.2).

The concrete adapters (:mod:`kiro`, :mod:`openai`, :mod:`claude`) are *skeletons*:
they implement the :class:`~dual_ai_orchestrator.providers.interface.ProviderAdapter`
Protocol so configuration-time capability validation (R20.5) and
Runtime_Governor availability probing (R20.4) work today, but wiring a real
backend is out of scope for this task. :meth:`invoke` therefore raises
:class:`ProviderNotWiredError`.

Critical control-plane constraint (R4.6 / R20.3 / R20.4): **no real provider SDK
may be imported at module top level.** Importing any adapter module must never
require the SDK to be installed. We therefore:

* probe SDK availability with :func:`importlib.util.find_spec`, which inspects
  the import system *without executing* the module (no pollution, no side
  effects, never raises ``ImportError``);
* defer any real ``import`` of the SDK to inside :meth:`invoke`, guarded by
  ``try/except ImportError`` so a missing SDK yields an actionable error rather
  than crashing the control plane.
"""

from __future__ import annotations

import importlib.util


class ProviderNotWiredError(NotImplementedError):
    """Raised when a skeleton adapter's :meth:`invoke` is called.

    The real backend transport is intentionally not implemented in task 10.2.
    Subclasses :class:`NotImplementedError` so callers can distinguish "skeleton,
    not yet wired" from genuine runtime failures.
    """


def sdk_installed(module_name: str) -> bool:
    """Return ``True`` if ``module_name`` is importable, without importing it.

    Uses :func:`importlib.util.find_spec` so the SDK is never actually loaded —
    this keeps the control plane free of provider SDK side effects (R20.3) while
    still letting :meth:`health_check` report a meaningful availability bit
    (R20.4). Never raises: a malformed or missing module simply reports
    ``False``.
    """
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        # find_spec may raise for partially-broken packages; treat as absent.
        return False
