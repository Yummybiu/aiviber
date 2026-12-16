"""Shared helpers for the aiviber-ide-decision-bridge MCP server tests.

Builds an in-memory SQLite database with a real Project + Constitution and an
:class:`AppRegistry` backed by a deterministic fake Supervisor adapter, so the
MCP tool handlers can be exercised without touching the network / real DeepSeek.

Feature: aiviber-ide-decision-bridge
"""

from __future__ import annotations

import json

from dual_ai_orchestrator.app.mcp_server import AppRegistry
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    ProviderRef,
    ResourceConstraint,
    Triage,
)
from dual_ai_orchestrator.persistence.constitution_repository import (
    ConstitutionRepository,
    ConstitutionService,
)
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.project_repository import (
    ProjectRepository,
    ProjectService,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


def body(result: list) -> dict:
    """Decode an MCP TextContent response into its JSON payload dict."""
    return json.loads(result[0].text)


def supervisor_json(
    *,
    triage: Triage = Triage.AUTO_DECIDE,
    decision: str = "选择方案 A",
    missing_evidence: str = "",
) -> str:
    """A scripted, schema-valid SupervisorDecision JSON completion."""
    return json.dumps(
        {
            "decision": decision,
            "why": "fake supervisor reasoning",
            "missing_evidence": missing_evidence,
            "required_validation": "",
            "allowed_actions": ["A"],
            "forbidden_shortcuts": [],
            "confidence": 0.8,
            "escalate_to_human": triage is Triage.ESCALATE_HUMAN,
            "triage": triage.value,
        }
    )


def make_project(conn, project_id: str = "proj-A") -> None:
    """Create a real Project + version-1 Constitution in ``conn``."""
    psvc = ProjectService(ProjectRepository(conn))
    res = psvc.create_project(
        goal="测试 MCP 决策桥",
        field="ML",
        artifact_type="paper_draft",
        executor_provider=ProviderRef(provider="kiro", model="x"),
        supervisor_provider=ProviderRef(provider="deepseek", model="v4"),
        project_id=project_id,
    )
    assert res.ok, res.errors
    csvc = ConstitutionService(ConstitutionRepository(conn))
    cres = csvc.create_constitution(
        project_id,
        identity="测试身份",
        central_question="问题?",
        primary_claim="主张",
        publication_target="ICML",
        ethics_policy="无",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.INTERPRETATION),
        priority=["a"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )
    assert cres.ok, cres


def build_registry(
    *,
    triage: Triage = Triage.AUTO_DECIDE,
    project_id: str | None = "proj-A",
    n_responses: int = 64,
    missing_evidence: str = "",
) -> AppRegistry:
    """Build an in-memory AppRegistry with a fake Supervisor scripted to ``triage``.

    When ``project_id`` is given, a real Project + Constitution is created so the
    PROJECT_NOT_FOUND path is not triggered.
    """
    conn = init_db(":memory:")
    if project_id is not None:
        make_project(conn, project_id)
    scripted = [
        supervisor_json(triage=triage, missing_evidence=missing_evidence)
        for _ in range(n_responses)
    ]
    fake = FakeProviderAdapter(scripted_responses=scripted)
    return AppRegistry(conn, supervisor=SupervisorRole(fake))
