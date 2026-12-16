"""Dual-AI Research Orchestrator.

A human-on-the-loop autonomous research workbench split into two mutually
distrusting planes:

* ``control_plane``   - deterministic, non-AI safety/runtime layer (boundary holder).
* ``cognitive_plane`` - AI roles (Executor / Supervisor / Verifier) + Orchestrator.
* ``providers``       - swappable model-backend adapter layer.
* ``persistence``     - SQLite-backed append-only event store and projections.
* ``common``          - shared types, presets and test utilities.

This module is the scaffolding entry point (spec task 1.1). Concrete domain
types and behaviour are implemented by later tasks.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
