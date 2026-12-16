"""Experiment-result intake + evidence-file verification (你跑实验 → AI 读结果).

The user runs experiments and drops outputs into ``<workspace>/inputs``; the
Executor reads those real files and cites them as evidence. These tests cover
the closing of the "fabricated evidence path" hole: a claim that cites files
which do not actually exist in the workspace is recorded as an evidence gap
(known limitation) the Verifier sees, while real input files verify as present.
Also covers the inputs/ scan that surfaces the user's result files to the loop.
"""

from __future__ import annotations

import os
import tempfile

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState


def _session_in(workspace: str) -> AutonomousSession:
    """Minimal session bound to a real workspace dir (no network/db wiring)."""
    s = object.__new__(AutonomousSession)
    s.workspace_dir = workspace
    s.inputs_dir = os.path.join(workspace, "inputs")
    os.makedirs(s.inputs_dir, exist_ok=True)
    s.project_id = "autonomous"
    s._state = _SessionState()
    return s


# --- evidence file existence partition --------------------------------------
def test_partition_present_vs_missing_evidence_files():
    with tempfile.TemporaryDirectory() as ws:
        s = _session_in(ws)
        # a real result file the user "produced"
        with open(os.path.join(s.inputs_dir, "metrics.json"), "w", encoding="utf-8") as fh:
            fh.write('{"acc": 0.78}')
        present, missing = s._partition_evidence_files(
            ["inputs/metrics.json", "inputs/does_not_exist.json", "[CLIP, 2021]"]
        )
        assert "inputs/metrics.json" in present
        assert "[CLIP, 2021]" in present  # a citation, not a checkable file path
        assert missing == ["inputs/does_not_exist.json"]


def test_missing_evidence_recorded_as_limitation_for_verifier():
    with tempfile.TemporaryDirectory() as ws:
        s = _session_in(ws)
        evidence, present, missing = s._evidence_from_claim_args({
            "statement": "方法X达到SOTA",
            "raw_evidence_references": ["inputs/ghost_results.json"],
        })
        assert missing == ["inputs/ghost_results.json"]
        assert not present
        # The Verifier sees the gap via known_limitations (so it won't trust it).
        assert any("不存在" in lim for lim in evidence["known_limitations"])


def test_real_evidence_file_verifies_present():
    with tempfile.TemporaryDirectory() as ws:
        s = _session_in(ws)
        with open(os.path.join(s.inputs_dir, "run42.csv"), "w", encoding="utf-8") as fh:
            fh.write("acc,0.78\n")
        evidence, present, missing = s._evidence_from_claim_args({
            "statement": "在 run42 上达到 0.78",
            "raw_evidence_references": ["inputs/run42.csv"],
        })
        assert present == ["inputs/run42.csv"]
        assert not missing
        # no fabricated-evidence limitation appended
        assert not any("不存在" in lim for lim in evidence["known_limitations"])


# --- inputs/ scan -----------------------------------------------------------
def test_scan_inputs_lists_user_result_files():
    with tempfile.TemporaryDirectory() as ws:
        s = _session_in(ws)
        with open(os.path.join(s.inputs_dir, "metrics.json"), "w", encoding="utf-8") as fh:
            fh.write("{}")
        sub = os.path.join(s.inputs_dir, "run_42")
        os.makedirs(sub)
        with open(os.path.join(sub, "log.txt"), "w", encoding="utf-8") as fh:
            fh.write("done")
        found = s._scan_inputs()
        assert "metrics.json" in found
        assert "run_42/log.txt" in found


def test_scan_inputs_empty_when_no_results():
    with tempfile.TemporaryDirectory() as ws:
        s = _session_in(ws)
        assert s._scan_inputs() == []
