"""Tests for the Kiro-API relay loader (config resolution + availability)."""

from __future__ import annotations

import pytest

from dual_ai_orchestrator.providers.kiro_api import (
    KIRO_DEFAULT_BASE_URL,
    KIRO_DEFAULT_EXECUTOR_MODEL,
    KIRO_DEFAULT_SUPERVISOR_MODEL,
    kiro_api_available,
    load_kiro_api_config,
    make_kiro_api_adapter,
)


def test_unavailable_without_key(monkeypatch) -> None:
    monkeypatch.delenv("KIRO_API_KEY", raising=False)
    assert kiro_api_available(env_file=None) is False
    with pytest.raises(RuntimeError):
        load_kiro_api_config(env_file=None)


def test_config_defaults(monkeypatch) -> None:
    monkeypatch.setenv("KIRO_API_KEY", "sk-test")
    monkeypatch.delenv("KIRO_BASE_URL", raising=False)
    monkeypatch.delenv("KIRO_EXECUTOR_MODEL", raising=False)
    monkeypatch.delenv("KIRO_SUPERVISOR_MODEL", raising=False)
    cfg = load_kiro_api_config(env_file=None)
    assert cfg.api_key == "sk-test"
    assert cfg.base_url == KIRO_DEFAULT_BASE_URL
    assert cfg.executor_model == KIRO_DEFAULT_EXECUTOR_MODEL
    assert cfg.supervisor_model == KIRO_DEFAULT_SUPERVISOR_MODEL


def test_config_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("KIRO_API_KEY", "sk-x")
    monkeypatch.setenv("KIRO_BASE_URL", "http://localhost:9999/v1")
    monkeypatch.setenv("KIRO_EXECUTOR_MODEL", "claude-opus-4.8")
    monkeypatch.setenv("KIRO_SUPERVISOR_MODEL", "glm-5")
    cfg = load_kiro_api_config(env_file=None)
    assert cfg.base_url == "http://localhost:9999/v1"
    assert cfg.executor_model == "claude-opus-4.8"
    assert cfg.supervisor_model == "glm-5"


def test_make_adapter_points_at_relay(monkeypatch) -> None:
    monkeypatch.setenv("KIRO_API_KEY", "sk-x")
    cfg = load_kiro_api_config(env_file=None)
    ad = make_kiro_api_adapter(cfg, name="executor", model="claude-sonnet-4.6")
    assert ad.name == "executor"
    assert ad.model == "claude-sonnet-4.6"
    assert ad.base_url == KIRO_DEFAULT_BASE_URL
