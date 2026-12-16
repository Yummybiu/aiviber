"""Durable, resumable AutonomousSession (the web Auto tab's project persistence).

The web Auto tab used to run on ``db_path=":memory:"`` with a hard 3-round cap,
so a project's entire state evaporated when the server stopped — incompatible
with "give a topic, drive it 0→100 over a long horizon, and be able to touch the
project". These tests cover the persistence + resume wiring:

* ``project_db_path`` / ``project_id_for`` give each workspace a durable,
  self-contained SQLite db and a stable project id.
* A session run against a disk db leaves its event stream behind.
* Reopening the same workspace recalls that history (``_recall_history``) and
  emits a ``resumed`` event so the next run continues instead of restarting.
"""

from __future__ import annotations

import json
import os
import queue
import tempfile

import pytest

from dual_ai_orchestrator.app.autonomous import (
    AutonomousSession,
    _SessionState,
    project_db_path,
    project_id_for,
)
from dual_ai_orchestrator.cognitive_plane.evidence_firewall import EvidenceFirewall
from dual_ai_orchestrator.cognitive_plane.verification_orchestrator import (
    VerificationOrchestrator,
)
from dual_ai_orchestrator.cognitive_plane.verifier import VerifierRole
from dual_ai_orchestrator.common.models import ProviderRef
from dual_ai_orchestrator.control_plane.cost_sentinel import CostSentinel
from dual_ai_orchestrator.control_plane.escalation_gateway import EscalationGateway
from dual_ai_orchestrator.control_plane.permission_gate import PermissionGate
from dual_ai_orchestrator.persistence.database import init_db
from dual_ai_orchestrator.persistence.event_store import EventStore
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter


class _FakeExecutor:
    """A scripted executor: writes a file and reports a one-line summary."""

    def __init__(self, summary: str = "完成了一步工作") -> None:
        self.summary = summary
        self.seen_messages: list = []

    def tool_loop_invoke(self, messages, tools, *, max_turns=10, on_event=None, on_tool_call=None):
        self.seen_messages.append(messages)
        return self.summary


def _wire_session_on_disk(task: str, workspace_dir: str, *, executor: _FakeExecutor) -> AutonomousSession:
    """Build a session bound to a durable db without touching the network."""
    s = object.__new__(AutonomousSession)
    s.task = task
    s.max_rounds = 1
    s.timeout = 30
    s.budget_limit = 5.0
    s.workspace_dir = workspace_dir
    os.makedirs(workspace_dir, exist_ok=True)
    s.project_id = project_id_for(workspace_dir)
    s._db_path = project_db_path(workspace_dir)
    s.persistent = True
    s.backend = "fake"
    s.executor_model = "exec"
    s.supervisor_model = "deepseek"

    import threading

    s._stop_event = threading.Event()
    s._queue = queue.Queue()
    s._state = _SessionState()
    s._last_review = ""

    sup = ProviderRef(provider="deepseek", model="deepseek-v4")
    ex = ProviderRef(provider="kiro", model="claude-sonnet-4.6")
    s._evidence_firewall = EvidenceFirewall(sup, verifier_candidates=(ex,))
    s._verifier_role = VerifierRole(FakeProviderAdapter(scripted_responses=[]))
    s._executor_adapter = executor
    s._supervisor_adapter = FakeProviderAdapter(scripted_responses=["APPROVED: 看起来不错"])
    return s


def _drain(s: AutonomousSession) -> list[dict]:
    evs = []
    while not s._queue.empty():
        ev = s._queue.get()
        if ev is not None:
            evs.append(ev)
    return evs


def _close(s: AutonomousSession) -> None:
    """Close the session's SQLite connection so Windows can remove the temp dir."""
    conn = getattr(s, "_conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


# --- helpers ----------------------------------------------------------------
def test_project_db_path_under_workspace():
    with tempfile.TemporaryDirectory() as d:
        ws = os.path.join(d, "my_paper")
        os.makedirs(ws)
        db = project_db_path(ws)
        assert db.endswith(os.path.join(".aiviber", "project.db"))
        assert os.path.isdir(os.path.dirname(db))


def test_project_id_derived_from_workspace_leaf():
    with tempfile.TemporaryDirectory() as d:
        assert project_id_for(os.path.join(d, "cross_domain_paper")) == "cross_domain_paper"


# --- persistence + resume ---------------------------------------------------
def test_run_persists_and_reopen_recalls_history():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        ws = os.path.join(d, "paper1")

        # --- first run: drive one round, leaving a durable event stream.
        ex1 = _FakeExecutor("第一轮：建立了论文大纲与方法框架")
        s1 = _wire_session_on_disk("搭建跨域动作识别论文框架", ws, executor=ex1)
        s1._run()
        evs1 = _drain(s1)
        assert any(e["type"] == "executor_done" for e in evs1)
        # No resume banner on a fresh project.
        assert not any(e["type"] == "resumed" for e in evs1)
        # The durable db file exists on disk.
        assert os.path.isfile(project_db_path(ws))
        _close(s1)

        # --- second run: same workspace → history is recalled.
        ex2 = _FakeExecutor("第二轮：在已有框架上补充实验设计")
        s2 = _wire_session_on_disk("继续推进", ws, executor=ex2)
        s2._run()
        evs2 = _drain(s2)
        resumed = [e for e in evs2 if e["type"] == "resumed"]
        assert resumed, "reopening a project with prior events must emit a resumed banner"
        assert resumed[0]["prior_rounds"] >= 1
        # The recalled history is injected into the first Executor turn.
        first_user_msg = ex2.seen_messages[0][-1]["content"]
        assert "已在进行中" in first_user_msg
        assert "论文大纲" in first_user_msg  # carried over from run 1's summary
        _close(s2)


def test_recall_history_none_for_fresh_project():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        ws = os.path.join(d, "fresh")
        ex = _FakeExecutor()
        s = _wire_session_on_disk("任务", ws, executor=ex)
        # wire only the event store (no prior run) and check recall is empty.
        s._conn = init_db(s._db_path)
        s._event_store = EventStore(s._conn)
        assert s._recall_history() is None
        _close(s)
