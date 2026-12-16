"""Runnable example scenarios for the dual-AI research orchestrator.

Currently hosts the MVP end-to-end test scenario fixture: the **SAM2 long-video
memory-failure diagnosis** research project (spec task 23.1). The fixture is
dependency-free and deterministic - it binds the three roles to controllable
fake adapters - so it can drive the system entry point and the MVP integration
tests without any real model backend.
"""

from dual_ai_orchestrator.examples.sam2_scenario import (
    SAM2_NON_GPU_WORK,
    SAM2_NOT_DOING_ACTIONS,
    Sam2Scenario,
    build_sam2_scenario,
    build_sam2_roles,
)

__all__ = [
    "Sam2Scenario",
    "build_sam2_scenario",
    "build_sam2_roles",
    "SAM2_NON_GPU_WORK",
    "SAM2_NOT_DOING_ACTIONS",
]
