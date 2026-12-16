"""Project registry — discover persisted autonomous projects under the workspace.

Each autonomous project lives in its own workspace folder with a durable
``.aiviber/project.db``. This module scans the workspace base, and for each
project reads its event stream to derive plan progress, so the UI can list
"projects you can resume" instead of making the user remember folder names.

Deterministic scan; best-effort (a broken/locked db is skipped, never raised).
"""

from __future__ import annotations

import os

from dual_ai_orchestrator.cognitive_plane.research_plan import derive_plan_state

__all__ = ["list_projects"]


def _project_progress(db_path: str, project_id: str) -> dict:
    """Read one project's plan progress from its durable db (best-effort)."""
    info = {"has_plan": False, "progress": [0, 0], "current_stage": None, "finished": False, "events": 0}
    try:
        from dual_ai_orchestrator.persistence.database import init_db
        from dual_ai_orchestrator.persistence.event_store import EventStore

        conn = init_db(db_path)
        try:
            events = EventStore(conn).query(project_id=project_id)
        finally:
            conn.close()
    except Exception:
        return info
    info["events"] = len(events)
    st = derive_plan_state(events)
    if st.has_plan:
        done, total = st.progress()
        info.update(
            has_plan=True,
            progress=[done, total],
            current_stage=(st.current_stage.title if st.current_stage else None),
            finished=st.finished,
        )
    return info


def list_projects(base_dir: str) -> list[dict]:
    """List persisted projects under ``base_dir`` with their plan progress.

    A project is any immediate subdirectory containing ``.aiviber/project.db``.
    Returns a list of dicts ``{name, progress, current_stage, finished, events,
    has_plan}`` sorted by name. Missing base dir → empty list.
    """
    if not base_dir or not os.path.isdir(base_dir):
        return []
    out: list[dict] = []
    try:
        entries = sorted(os.listdir(base_dir))
    except OSError:
        return []
    for name in entries:
        proj_dir = os.path.join(base_dir, name)
        db_path = os.path.join(proj_dir, ".aiviber", "project.db")
        if not (os.path.isdir(proj_dir) and os.path.isfile(db_path)):
            continue
        info = _project_progress(db_path, name)
        info["name"] = name
        out.append(info)
    return out
