"""Property 9: resolve_incident round-trip into the event stream.

Feature: aiviber-ide-decision-bridge
"""

from __future__ import annotations

from datetime import datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from dual_ai_orchestrator.app.mcp_server import (
    handle_request_decision,
    handle_resolve_incident,
)
from dual_ai_orchestrator.common.models import Triage

from tests._mcp_helpers import body, build_registry

_nonblank = st.text(min_size=1).filter(lambda s: s.strip())


def _create_incident(reg) -> str:
    resp = body(
        handle_request_decision(
            reg,
            {
                "project_id": "proj-A",
                "context": "需要确认",
                "decision_to_make": "publish the paper externally",
                "options": ["A", "B"],
            },
        )
    )
    assert resp.get("escalated") is True
    return resp["incident_id"]


@settings(max_examples=100)
@given(resolution=_nonblank)
def test_property_9_resolve_round_trip(resolution) -> None:
    reg = build_registry(triage=Triage.ESCALATE_HUMAN)
    incident_id = _create_incident(reg)

    resp = body(
        handle_resolve_incident(
            reg,
            {
                "project_id": "proj-A",
                "incident_id": incident_id,
                "resolution": resolution,
            },
        )
    )
    assert resp["incident_id"] == incident_id
    # resolved_at is a valid ISO-8601 timestamp
    datetime.fromisoformat(resp["resolved_at"])

    # An INCIDENT_RESOLVED event must exist with matching incident_id in payload.
    app = reg.get("proj-A")
    events = app.event_store.query(project_id="proj-A")
    resolved = [e for e in events if e.event_type.value == "INCIDENT_RESOLVED"]
    assert any(e.payload_json.get("incident_id") == incident_id for e in resolved)


def test_resolve_unknown_incident_rejected() -> None:
    reg = build_registry(triage=Triage.ESCALATE_HUMAN)
    resp = body(
        handle_resolve_incident(
            reg,
            {"project_id": "proj-A", "incident_id": "nope", "resolution": "x"},
        )
    )
    assert resp.get("error") == "INCIDENT_NOT_FOUND_OR_ALREADY_RESOLVED"


def test_resolve_twice_rejected() -> None:
    reg = build_registry(triage=Triage.ESCALATE_HUMAN)
    incident_id = _create_incident(reg)
    args = {"project_id": "proj-A", "incident_id": incident_id, "resolution": "ok"}
    first = body(handle_resolve_incident(reg, args))
    assert first.get("incident_id") == incident_id
    second = body(handle_resolve_incident(reg, args))
    assert second.get("error") == "INCIDENT_NOT_FOUND_OR_ALREADY_RESOLVED"


def test_resolve_blank_resolution_rejected() -> None:
    reg = build_registry(triage=Triage.ESCALATE_HUMAN)
    incident_id = _create_incident(reg)
    resp = body(
        handle_resolve_incident(
            reg,
            {"project_id": "proj-A", "incident_id": incident_id, "resolution": "  "},
        )
    )
    assert resp.get("error") == "INVALID_INPUT"
