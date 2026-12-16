"""Common Hypothesis presets (spec task 1.1).

The design's Testing Strategy mandates ``@settings(max_examples=100)`` as the
baseline, with critical idempotency / recovery / ledger / budget properties
allowed to run more examples. These reusable presets keep that policy in one
place so every property test in later tasks can simply decorate with
``@COMMON_SETTINGS`` or ``@CRITICAL_SETTINGS``.

``tests/conftest.py`` additionally registers matching named Hypothesis profiles
so the example budget can be tuned from the command line (e.g. ``--hypothesis``
profile selection) without editing tests.
"""

from __future__ import annotations

from hypothesis import HealthCheck, settings

#: Baseline preset for property tests (design Testing Strategy: 100+ iterations).
COMMON_SETTINGS = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

#: Higher-iteration preset for safety-critical invariants
#: (idempotency / recovery / ledger / budget).
CRITICAL_SETTINGS = settings(
    max_examples=500,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

__all__ = ["COMMON_SETTINGS", "CRITICAL_SETTINGS"]
