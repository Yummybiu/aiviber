"""Property 10: multi-project data isolation.

Feature: aiviber-ide-decision-bridge
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.app.mcp_server import (
    AppRegistry,
    handle_list_pending_incidents,
    handle_request_decision,
)
from dual_ai_orchestrator.cognitive_plane.supervisor import SupervisorRole
from dual_ai_orchestrator.common.models import Triage
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter

from tests._mcp_helpers import body, make_project, supervisor_json


def _two_project_registry() -> AppRegistry:
    conn = init_db(":memory:")
    make_project(conn, "proj-A")
    make_project(conn, "proj-B")
    scripted = [supervisor_json(triage=Triage.ESCALATE_HUMAN) for _ in range(64)]
    fake = FakeProviderAdapter(scripted_responses=scripted)
    return AppRegistry(conn, supervisor=SupervisorRole(fake))


@settings(max_examples=50)
@given(n=st.integers(min_value=1, max_value=4))
def test_property_10_isolation(n) -> None:
    reg = _two_project_registry()
    # Create n incidents on project A.
    for i in range(n):
        resp = body(
            handle_request_decision(
                reg,
                {
                    "project_id": "proj-A",
                    "context": f"ctx {i}",
                    "decision_to_make": "publish the paper externally",
                    "options": ["A", "B"],
                },
            )
        )
        assert resp.get("escalated") is True

    # Project B must see no incidents.
    listed_b = body(handle_list_pending_incidents(reg, {"project_id": "proj-B"}))
    assert listed_b["incidents"] == []

    # Project A sees its own.
    listed_a = body(handle_list_pending_incidents(reg, {"project_id": "proj-A"}))
    assert len(listed_a["incidents"]) >= 1


def test_registry_distinct_instances() -> None:
    reg = _two_project_registry()
    assert reg.get("proj-A") is not reg.get("proj-B")
