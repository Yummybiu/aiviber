"""Unit tests for project creation & configuration validation (spec task 11.1).

Covers Requirement 1 acceptance criteria against a real on-disk SQLite database
and the existing ``projects`` table (schema is reused, never recreated):

* R1.1 valid create -> persists a row and returns a unique project id;
* R1.2 missing required field -> rejected, nothing persisted;
* R1.3/R1.4/R1.7 Iteration_Limit default 20, non-integer / out-of-range rejected;
* R1.5/R1.6 separate backends; Executor == Supervisor instance rejected;
* R1.8 artifact type outside the predefined set rejected;
* R1.9 unspecified Verifier falls back to the Supervisor backend, stateless.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.common.models import ProviderRef
from dual_ai_orchestrator.persistence import (
    PREDEFINED_ARTIFACT_TYPES,
    ProjectRepository,
    ProjectService,
    init_db,
)


@pytest.fixture
def conn(tmp_path) -> sqlite3.Connection:
    c = init_db(tmp_path / "orchestrator.db")
    try:
        yield c
    finally:
        c.close()


@pytest.fixture
def service(conn: sqlite3.Connection) -> ProjectService:
    return ProjectService(ProjectRepository(conn))


# Distinct, valid provider refs reused across tests.
EXEC = ProviderRef(provider="openai", model="gpt-4o")
SUP = ProviderRef(provider="anthropic", model="claude-3-5-sonnet")
ARTIFACT = next(iter(sorted(PREDEFINED_ARTIFACT_TYPES)))


def _row_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]


# --- R1.1 happy path ---------------------------------------------------------
def test_create_valid_project_persists_and_returns_id(conn, service) -> None:
    result = service.create_project(
        goal="Diagnose long-video memory failure in SAM2",
        field="vision-language models",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
    )
    assert result.ok is True
    assert result.project_id
    assert _row_count(conn) == 1
    # Round-trips from the database.
    fetched = ProjectRepository(conn).get(result.project_id)
    assert fetched is not None
    assert fetched.goal == "Diagnose long-video memory failure in SAM2"
    assert fetched.executor_provider == EXEC
    assert fetched.supervisor_provider == SUP


def test_default_iteration_limit_is_20(conn, service) -> None:
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
    )
    assert result.ok is True
    assert result.project.iteration_limit == 20  # R1.4
    assert ProjectRepository(conn).get(result.project_id).iteration_limit == 20


@pytest.mark.parametrize("limit", [1, 20, 100])
def test_iteration_limit_accepts_in_range(service, limit) -> None:
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
        iteration_limit=limit,
    )
    assert result.ok is True
    assert result.project.iteration_limit == limit


# --- R1.2 missing required fields -> reject, nothing persisted ---------------
@pytest.mark.parametrize("missing", ["goal", "field", "artifact_type"])
def test_missing_required_field_rejected_and_not_persisted(conn, service, missing) -> None:
    kwargs = dict(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
    )
    kwargs[missing] = None
    result = service.create_project(**kwargs)
    assert result.ok is False
    assert any(e.field == missing for e in result.errors)
    assert _row_count(conn) == 0  # R1.2 nothing created


def test_empty_string_required_field_rejected(conn, service) -> None:
    result = service.create_project(
        goal="",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
    )
    assert result.ok is False
    assert any(e.field == "goal" and e.code == "missing" for e in result.errors)
    assert _row_count(conn) == 0


# --- R1.1 length bounds ------------------------------------------------------
def test_goal_too_long_rejected(conn, service) -> None:
    result = service.create_project(
        goal="x" * 2001,
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
    )
    assert result.ok is False
    assert any(e.field == "goal" and e.code == "out_of_range" for e in result.errors)
    assert _row_count(conn) == 0


def test_field_too_long_rejected(conn, service) -> None:
    result = service.create_project(
        goal="g",
        field="y" * 501,
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
    )
    assert result.ok is False
    assert any(e.field == "field" and e.code == "out_of_range" for e in result.errors)
    assert _row_count(conn) == 0


# --- R1.7 iteration limit invalid / out of range -----------------------------
@pytest.mark.parametrize("bad", ["20", 20.5, True, 1.0])
def test_non_integer_iteration_limit_rejected(conn, service, bad) -> None:
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
        iteration_limit=bad,
    )
    assert result.ok is False
    assert any(e.field == "iteration_limit" and e.code == "invalid" for e in result.errors)
    assert _row_count(conn) == 0  # R1.7 preserved: not created


@pytest.mark.parametrize("bad", [0, -1, 101, 1000])
def test_out_of_range_iteration_limit_rejected(conn, service, bad) -> None:
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
        iteration_limit=bad,
    )
    assert result.ok is False
    assert any(
        e.field == "iteration_limit" and e.code == "out_of_range" for e in result.errors
    )
    assert _row_count(conn) == 0


# --- R1.8 artifact type predefined set ---------------------------------------
def test_unknown_artifact_type_rejected(conn, service) -> None:
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type="not_a_real_artifact_type",
        executor_provider=EXEC,
        supervisor_provider=SUP,
    )
    assert result.ok is False
    assert any(
        e.field == "artifact_type" and e.code == "not_in_predefined_set"
        for e in result.errors
    )
    assert _row_count(conn) == 0


# --- R1.6 Executor == Supervisor instance ------------------------------------
def test_executor_equals_supervisor_rejected(conn, service) -> None:
    same = ProviderRef(provider="openai", model="gpt-4o")
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=same,
        supervisor_provider=ProviderRef(provider="openai", model="gpt-4o"),
    )
    assert result.ok is False
    assert any(e.code == "duplicate_model_instance" for e in result.errors)
    assert _row_count(conn) == 0


def test_executor_supervisor_same_provider_different_model_ok(service) -> None:
    # Same provider, different model => different instances, allowed.
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=ProviderRef(provider="openai", model="gpt-4o"),
        supervisor_provider=ProviderRef(provider="openai", model="gpt-4o-mini"),
    )
    assert result.ok is True


# --- R1.9 verifier fallback to supervisor backend, stateless -----------------
def test_unspecified_verifier_falls_back_to_supervisor_stateless(service) -> None:
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
    )
    assert result.ok is True
    assert result.project.verifier_provider is None
    vc = result.verifier_config
    assert vc.uses_supervisor_backend is True
    assert vc.stateless is True
    assert vc.provider == SUP  # R1.9 same backend as Supervisor


def test_specified_verifier_uses_its_own_backend_stateless(service) -> None:
    verifier = ProviderRef(provider="google", model="gemini-1.5-pro")
    result = service.create_project(
        goal="g",
        field="f",
        artifact_type=ARTIFACT,
        executor_provider=EXEC,
        supervisor_provider=SUP,
        verifier_provider=verifier,
    )
    assert result.ok is True
    assert result.project.verifier_provider == verifier
    vc = result.verifier_config
    assert vc.uses_supervisor_backend is False
    assert vc.stateless is True
    assert vc.provider == verifier


# --- multiple errors accumulate; still nothing persisted ---------------------
def test_multiple_errors_accumulate(conn, service) -> None:
    result = service.create_project(
        goal=None,
        field=None,
        artifact_type="bogus",
        executor_provider=EXEC,
        supervisor_provider=EXEC,  # also duplicate
        iteration_limit=999,
    )
    assert result.ok is False
    fields = {e.field for e in result.errors}
    assert {"goal", "field", "artifact_type", "iteration_limit"} <= fields
    assert _row_count(conn) == 0
