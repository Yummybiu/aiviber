"""System entry point: deterministic assembly + control-panel entries (task 23.3).

This package is the single wiring point that ties the deterministic control
plane and the AI cognitive plane into one runnable system, plus the operator
entries over it:

* :mod:`dual_ai_orchestrator.app.assembly` - :class:`OrchestratorApp`, the wired
  facade, with :func:`build_app` / :func:`build_sam2_app` builders.
* :mod:`dual_ai_orchestrator.app.cli` - a dependency-free local CLI control panel
  (:func:`run_cli`).
* :mod:`dual_ai_orchestrator.app.server` - an optional FastAPI control panel
  (extra ``server``). **Local-only, no authentication** - see that module.

The canonical persistence services are re-exported for convenience so callers
can reach them through ``dual_ai_orchestrator.app`` as the scenario fixtures and
docs reference.
"""

from dual_ai_orchestrator.app.assembly import (
    WIRED_COMPONENTS,
    AppConfig,
    OrchestratorApp,
    build_app,
    build_sam2_app,
)
from dual_ai_orchestrator.persistence.constitution_repository import ConstitutionService
from dual_ai_orchestrator.persistence.project_repository import ProjectService

__all__ = [
    "AppConfig",
    "OrchestratorApp",
    "build_app",
    "build_sam2_app",
    "WIRED_COMPONENTS",
    "ProjectService",
    "ConstitutionService",
]
