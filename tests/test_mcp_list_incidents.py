"""Property 8: list_pending_incidents matches actual incident-ledger state.

Feature: aiviber-ide-decision-bridge
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.app.mcp_server import (
    handle_list_pending_incidents,
    handle_request_decision,
)
from dual_ai_orchestrator.common.models import Triage

from tests._mcp_helpers import body, build_registry

_REQUIRED_FIELDS = {
    "incident_id",
    "what_happened",
    "suggested_human_action",
    "options",
    "irreversible_occurred",
}

_p34 = st.sampled_from(
    [
        "publish the paper externally",
        "submit paper",
        "abandon the research direction",
        "delete permanently the raw data",
    ]
)


@settings(max_examples=50)
@given(decisions=st.lists(_p34, min_size=0, max_size=4))
def test_property_8_list_matches_state(decisions) -> None:
    reg = build_registry(triage=Triage.ESCALATE_HUMAN)
    created_ids: set[str] = set()
    for i, decision in enumerate(decisions):
        resp = body(
            handle_request_decision(
                reg,
                {
                    "project_id": "proj-A",
                    "context": f"上下文 {i}",
                    "decision_to_make": decision,
                    "options": ["A", "B"],
                },
            )
        )
        if resp.get("escalated"):
            created_ids.add(resp["incident_id"])

    listed = body(handle_list_pending_incidents(reg, {"project_id": "proj-A"}))
    listed_ids = {inc["incident_id"] for inc in listed["incidents"]}
    assert listed_ids == created_ids
    for inc in listed["incidents"]:
        assert _REQUIRED_FIELDS <= set(inc.keys())


def test_property_8_empty_returns_empty_list() -> None:
    reg = build_registry(triage=Triage.ESCALATE_HUMAN)
    listed = body(handle_list_pending_incidents(reg, {"project_id": "proj-A"}))
    assert listed["incidents"] == []


def test_list_blank_project_id_rejected() -> None:
    reg = build_registry()
    resp = body(handle_list_pending_incidents(reg, {"project_id": "   "}))
    assert resp.get("error") == "INVALID_INPUT"
