"""Double-start guard for a project run (UX deep-dive wave-1 ②).

Closing the browser leaves the background _AutoStream thread running; reopening
and starting again would race two writers on one workspace. _AutoStream tracks
active projects so a double-start is refused and the UI can warn. These tests
lock the active-registry contract and the refusal path.
"""

from __future__ import annotations

import dual_ai_orchestrator.app.unified_web as web


def _drain(stream):
    out = []
    for ev in stream.events():
        out.append(ev)
    return out


def setup_function(_):
    web._AutoStream._active.clear()


def test_is_active_false_by_default():
    assert web._AutoStream.is_active("anyproj") is False


def test_active_registry_tracks_project():
    web._AutoStream._active["paper1"] = True
    assert web._AutoStream.is_active("paper1") is True
    assert web._AutoStream.is_active("paper2") is False


def test_double_start_refused():
    # Simulate paper1 already running, then start a second _AutoStream for it.
    web._AutoStream._active["paper1"] = True
    s = web._AutoStream("任务", project="paper1")
    s._q = __import__("queue").Queue()
    s._run()  # synchronous: should refuse immediately
    evs = _drain(s)
    assert any(e.get("type") == "error" and "正在后台运行" in e.get("message", "") for e in evs), evs


def test_empty_project_normalises_to_project_key():
    web._AutoStream._active["project"] = True
    # an empty project name maps to the "project" key (matches workspace default)
    assert web._AutoStream.is_active("project") is True
    s = web._AutoStream("任务", project="")
    s._q = __import__("queue").Queue()
    s._run()
    evs = _drain(s)
    assert any(e.get("type") == "error" for e in evs)
