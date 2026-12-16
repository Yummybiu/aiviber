"""Tool registration + JSON Schema example tests (task 8.2).

Feature: aiviber-ide-decision-bridge
Verifies the three tools are advertised with complete input schemas.
"""

from __future__ import annotations

from dual_ai_orchestrator.app.mcp_server import SERVER_NAME, _tool_defs, build_mcp_server
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.app.mcp_server import AppRegistry

_EXPECTED = {
    "request_decision": ["project_id", "context", "decision_to_make", "options"],
    "list_pending_incidents": ["project_id"],
    "resolve_incident": ["project_id", "incident_id", "resolution"],
}


def test_three_tools_advertised() -> None:
    tools = _tool_defs()
    names = {t.name for t in tools}
    assert names == set(_EXPECTED)


def test_tool_schemas_have_required_params_with_types_and_descriptions() -> None:
    tools = {t.name: t for t in _tool_defs()}
    for name, required in _EXPECTED.items():
        schema = tools[name].inputSchema
        assert schema["type"] == "object"
        assert set(schema["required"]) == set(required)
        props = schema["properties"]
        for param in required:
            assert "type" in props[param], f"{name}.{param} missing type"
            assert props[param].get("description"), f"{name}.{param} missing description"


def test_request_decision_options_min_items() -> None:
    tools = {t.name: t for t in _tool_defs()}
    options_schema = tools["request_decision"].inputSchema["properties"]["options"]
    assert options_schema["type"] == "array"
    assert options_schema["minItems"] == 2


def test_build_mcp_server_name() -> None:
    conn = init_db(":memory:")
    server = build_mcp_server(AppRegistry(conn))
    assert server.name == SERVER_NAME
