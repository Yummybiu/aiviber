"""Real model-usage accounting (the cost/usage dashboard's data source).

The autonomous loop calls the relay adapters directly, never reserving against
CostSentinel — so CostSentinel.totals() is always 0 for a web session. Instead
usage is counted honestly from real calls: every model call is counted per role,
tokens are summed only from a Completion's raw["usage"] (never estimated). These
tests lock that behaviour and the snapshot shape the dashboard consumes.
"""

from __future__ import annotations

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState


class _Comp:
    def __init__(self, total_tokens=None):
        self.raw = {"usage": {"total_tokens": total_tokens}} if total_tokens is not None else {}


def _bare_session(budget=5.0) -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s._state = _SessionState()
    s.budget_limit = budget
    return s


# --- counting ---------------------------------------------------------------
def test_call_counted_per_role():
    s = _bare_session()
    s._record_usage("executor")
    s._record_usage("supervisor")
    s._record_usage("supervisor")
    s._record_usage("verifier")
    assert s._state.model_calls == {"executor": 1, "supervisor": 2, "verifier": 1}


def test_tokens_summed_only_when_relay_provides():
    s = _bare_session()
    s._record_usage("supervisor", _Comp(total_tokens=120))
    s._record_usage("supervisor", _Comp(total_tokens=80))
    assert s._state.total_tokens == 200
    assert s._state.tokens_known is True


def test_tokens_never_estimated_when_absent():
    s = _bare_session()
    s._record_usage("executor")  # no completion → no tokens
    s._record_usage("supervisor", _Comp(total_tokens=None))  # usage absent
    assert s._state.total_tokens == 0
    assert s._state.tokens_known is False


# --- snapshot shape (consumed by the dashboard) -----------------------------
def test_snapshot_shape_with_tokens():
    s = _bare_session(budget=8.0)
    s._record_usage("executor")
    s._record_usage("supervisor", _Comp(total_tokens=50))
    snap = s._usage_snapshot()
    assert snap["model_calls"]["executor"] == 1
    assert snap["total_calls"] == 2
    assert snap["total_tokens"] == 50
    assert snap["budget_limit"] == 8.0


def test_snapshot_tokens_none_when_unknown():
    s = _bare_session()
    s._record_usage("executor")
    snap = s._usage_snapshot()
    assert snap["total_tokens"] is None  # honest: don't fabricate a number
    assert snap["total_calls"] == 1


def test_unknown_role_is_tracked():
    s = _bare_session()
    s._record_usage("custom_role")
    assert s._state.model_calls["custom_role"] == 1
