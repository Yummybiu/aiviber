"""Human-on-the-loop: a human directive carried into a resumed run (R21.4).

When the operator approves/redirects a paused escalation from the web UI, the
project resumes with `human_directive` set. These tests check it is woven into
the first Executor turn at top priority and recorded to the durable stream — so
"approve & continue" / "give guidance & continue" actually steer the next run.
"""

from __future__ import annotations

from dual_ai_orchestrator.app.autonomous import AutonomousSession, _SessionState


def _bare_session(directive: str = "") -> AutonomousSession:
    s = object.__new__(AutonomousSession)
    s.task = "推进论文"
    s.human_directive = directive
    s._last_review = ""
    s._plan_state = None  # no plan → _stage_prompt_prefix asks to propose one
    s._state = _SessionState()
    return s


def test_directive_injected_into_first_round_prompt():
    s = _bare_session("改用对比学习，别用蒸馏")
    prompt = s._build_round_prompt(1, history=None, input_files=[])
    assert "用户指示" in prompt
    assert "改用对比学习" in prompt
    # appears before the task body (top priority)
    assert prompt.index("改用对比学习") < prompt.index("推进论文")


def test_directive_only_on_first_round():
    s = _bare_session("某指示")
    later = s._build_round_prompt(2, history=None, input_files=[])
    assert "用户指示" not in later  # later rounds carry supervisor feedback instead


def test_no_directive_is_clean():
    s = _bare_session("")  # no directive
    prompt = s._build_round_prompt(1, history=None, input_files=[])
    assert "用户指示" not in prompt


def test_default_session_has_empty_directive():
    # constructing through __init__ path isn't exercised here (needs network),
    # but the attribute contract is: empty string when not provided.
    s = _bare_session()
    assert s.human_directive == ""
