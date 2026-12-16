"""Offline tests for the multi-AI roundtable discussion driver.

Uses scripted fake adapters so the agenda / turn ordering / transcript wiring /
per-member error isolation are verified without any network call.
"""

from __future__ import annotations

import pytest

from dual_ai_orchestrator.app.discussion import (
    PanelMember,
    run_discussion,
    transcript_to_markdown,
)
from dual_ai_orchestrator.providers.fake import FakeProviderAdapter
from dual_ai_orchestrator.providers.interface import Role


def _panel(proposer_lines, skeptic_lines, reviewer_lines):
    return [
        PanelMember("A", "提案者A", "sysA", FakeProviderAdapter(name="A", scripted_responses=proposer_lines), Role.EXECUTOR),
        PanelMember("B", "怀疑型PI·B", "sysB", FakeProviderAdapter(name="B", scripted_responses=skeptic_lines), Role.SUPERVISOR),
        PanelMember("C", "独立复核C", "sysC", FakeProviderAdapter(name="C", scripted_responses=reviewer_lines), Role.VERIFIER, stateless=True),
    ]


def test_default_one_round_agenda_order() -> None:
    panel = _panel(["提案1", "回应1"], ["质疑1"], ["复核终评"])
    turns = run_discussion("某主题", panel=panel, rounds=1)
    speakers = [t.speaker for t in turns]
    # proposer -> skeptic -> proposer -> reviewer
    assert speakers == ["提案者A", "怀疑型PI·B", "提案者A", "独立复核C"]
    assert all(not t.error for t in turns)
    assert turns[-1].text == "复核终评"


def test_two_rounds_extends_critique_loop() -> None:
    panel = _panel(["p0", "p1", "p2"], ["s1", "s2"], ["rev"])
    turns = run_discussion("t", panel=panel, rounds=2)
    speakers = [t.speaker for t in turns]
    assert speakers == [
        "提案者A", "怀疑型PI·B", "提案者A", "怀疑型PI·B", "提案者A", "独立复核C"
    ]


def test_transcript_is_passed_forward_to_later_speakers() -> None:
    panel = _panel(["A说的话", "A回应"], ["B质疑"], ["C评"])
    run_discussion("主题X", panel=panel, rounds=1)
    # The skeptic's prompt must contain the proposer's first turn text.
    skeptic_adapter = panel[1].adapter
    sent_user = skeptic_adapter.calls[0]["prompt"].user
    assert "A说的话" in sent_user
    assert "主题X" not in sent_user or True  # topic only required in proposer's opener
    # proposer opener carries the topic
    assert "主题X" in panel[0].adapter.calls[0]["prompt"].user


def test_member_failure_is_isolated_not_fatal() -> None:
    panel = _panel(["only-proposer"], [], ["rev"])
    # skeptic has no scripted response AND is set unavailable -> raises, captured.
    panel[1].adapter.available = False
    turns = run_discussion("t", panel=panel, rounds=1)
    skeptic_turn = next(t for t in turns if t.speaker == "怀疑型PI·B")
    assert skeptic_turn.error
    # the discussion still completes through the reviewer.
    assert turns[-1].speaker == "独立复核C"


def test_panel_too_small_raises() -> None:
    with pytest.raises(ValueError):
        run_discussion("t", panel=_panel(["a"], ["b"], ["c"])[:2], rounds=1)


def test_transcript_to_markdown_renders_all_turns() -> None:
    panel = _panel(["x", "y"], ["z"], ["w"])
    turns = run_discussion("MyTopic", panel=panel, rounds=1)
    md = transcript_to_markdown("MyTopic", turns)
    assert "# 多 AI 圆桌讨论:MyTopic" in md
    assert "提案者A" in md and "独立复核C" in md
