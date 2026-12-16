"""Project registry — discover persisted projects under the workspace.

The UI lists "projects you can resume" instead of making the user remember
folder names. These tests build real per-project dbs under a temp base and check
discovery + plan-progress derivation, plus graceful handling of empty/absent base.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from datetime import datetime, timezone

from dual_ai_orchestrator.app.project_registry import list_projects
from dual_ai_orchestrator.cognitive_plane.research_plan import (
    DEFAULT_STAGE_TEMPLATE,
    ResearchPlan,
)
from dual_ai_orchestrator.common.models import Event, EventType
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore


def _make_project(base: str, name: str, *, plan: bool = True, completed: list[str] | None = None):
    """Create a persisted project db under base/name/.aiviber/project.db."""
    db = os.path.join(base, name, ".aiviber", "project.db")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    conn = init_db(db)
    store = EventStore(conn)

    def _append(et: EventType, payload: dict):
        store.append(Event(
            event_id=str(uuid.uuid4()), project_id=name, task_id="t",
            event_type=et, payload_json=payload, created_at=datetime.now(timezone.utc),
            actor_type="control_plane", actor_id="autonomous",
            constitution_version=1, correlation_id=str(uuid.uuid4()), causation_id=None,
        ))

    if plan:
        _append(EventType.PLAN_CREATED, {"stages": ResearchPlan(DEFAULT_STAGE_TEMPLATE).to_list()})
        for sid in (completed or []):
            _append(EventType.STAGE_COMPLETED, {"stage_id": sid})
    conn.close()


def test_absent_base_returns_empty():
    assert list_projects(os.path.join(tempfile.gettempdir(), "no_such_dir_xyz")) == []


def test_discovers_projects_with_progress():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as base:
        _make_project(base, "paper_a", completed=["survey", "method"])
        _make_project(base, "paper_b", completed=[])
        # a non-project folder is ignored
        os.makedirs(os.path.join(base, "random_folder"))

        projects = list_projects(base)
        names = {p["name"] for p in projects}
        assert names == {"paper_a", "paper_b"}

        a = next(p for p in projects if p["name"] == "paper_a")
        assert a["has_plan"] is True
        assert a["progress"] == [2, len(DEFAULT_STAGE_TEMPLATE)]
        assert a["current_stage"]  # some stage is current
        assert a["events"] >= 3

        b = next(p for p in projects if p["name"] == "paper_b")
        assert b["progress"] == [0, len(DEFAULT_STAGE_TEMPLATE)]


def test_sorted_by_name():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as base:
        _make_project(base, "zeta")
        _make_project(base, "alpha")
        names = [p["name"] for p in list_projects(base)]
        assert names == ["alpha", "zeta"]
