"""Unit tests for project constitution config & versioning (spec task 11.2).

Covers Requirement 2 + R29.1/R29.2 against a real on-disk SQLite database and
the existing versioned ``constitutions`` table (schema reused, never recreated):

* R2.1/R2.2 five required fields incl. protected fields; missing -> rejected,
  nothing persisted;
* R2.6 paused-state amendment generates a new monotonically increasing version;
* R2.7 amendment with an empty/invalid field rejected, original preserved;
* R2.4 resource_constraints non-GPU work guardrail;
* R29.1/R29.2 version is monotonic and exposed as the effective version to bind.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.common.models import (
    ClaimLevel,
    ClaimPolicy,
    ProjectConstitution,
    ResourceConstraint,
)
from dual_ai_orchestrator.persistence import (
    ConstitutionRepository,
    ConstitutionService,
    init_db,
)

PROJECT = "proj-1"


@pytest.fixture
def conn(tmp_path) -> sqlite3.Connection:
    c = init_db(tmp_path / "orchestrator.db")
    try:
        yield c
    finally:
        c.close()


@pytest.fixture
def service(conn: sqlite3.Connection) -> ConstitutionService:
    return ConstitutionService(ConstitutionRepository(conn))


def _valid_kwargs(**overrides):
    kwargs = dict(
        identity="SAM2 memory-failure researcher",
        central_question="Why does SAM2 lose memory on long videos?",
        primary_claim="A memory bank overflow causes the failure",
        publication_target="CVPR 2026",
        ethics_policy="No fabricated results; cite all sources",
        claim_policy=ClaimPolicy(max_claim_level=ClaimLevel.INTERPRETATION),
        priority=["correctness", "novelty"],
        resource_constraints=ResourceConstraint(allow_gpu=False),
    )
    kwargs.update(overrides)
    return kwargs


def _const_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM constitutions").fetchone()[0]


# --- R2.1 happy path: create version 1 ---------------------------------------
def test_create_valid_constitution_persists_version_1(conn, service) -> None:
    result = service.create_constitution(PROJECT, **_valid_kwargs())
    assert result.ok is True
    assert result.version == 1
    assert _const_count(conn) == 1
    fetched = ConstitutionRepository(conn).get_latest(PROJECT)
    assert isinstance(fetched, ProjectConstitution)
    assert fetched.central_question.startswith("Why does SAM2")
    assert fetched.primary_claim == "A memory bank overflow causes the failure"


# --- R2.2 missing required field -> reject, nothing persisted ----------------
@pytest.mark.parametrize(
    "missing",
    [
        "identity",
        "central_question",
        "primary_claim",
        "publication_target",
        "ethics_policy",
        "claim_policy",
        "priority",
        "resource_constraints",
    ],
)
def test_missing_required_field_rejected_and_not_persisted(conn, service, missing) -> None:
    kwargs = _valid_kwargs()
    kwargs[missing] = None
    result = service.create_constitution(PROJECT, **kwargs)
    assert result.ok is False
    assert any(e.field == missing for e in result.errors)
    assert _const_count(conn) == 0  # R2.2 nothing created


def test_empty_protected_field_rejected(conn, service) -> None:
    result = service.create_constitution(PROJECT, **_valid_kwargs(primary_claim=""))
    assert result.ok is False
    assert any(e.field == "primary_claim" and e.code == "missing" for e in result.errors)
    assert _const_count(conn) == 0


def test_empty_priority_list_rejected(conn, service) -> None:
    result = service.create_constitution(PROJECT, **_valid_kwargs(priority=[]))
    assert result.ok is False
    assert any(e.field == "priority" for e in result.errors)
    assert _const_count(conn) == 0


# --- R2.6 paused-state amendment -> new monotonic version --------------------
def test_amend_while_paused_creates_new_version(conn, service) -> None:
    service.create_constitution(PROJECT, **_valid_kwargs())
    result = service.amend_constitution(
        PROJECT, session_status="PAUSED", priority=["correctness", "novelty", "speed"]
    )
    assert result.ok is True
    assert result.version == 2  # R29.1 monotonically increasing
    assert result.constitution.priority == ["correctness", "novelty", "speed"]
    # Both versions are preserved (versioned table is append-only at row level).
    assert _const_count(conn) == 2
    assert service.effective_version(PROJECT) == 2  # R29.2 effective version


def test_amend_only_changes_supplied_fields(service) -> None:
    service.create_constitution(PROJECT, **_valid_kwargs())
    result = service.amend_constitution(
        PROJECT, session_status="PAUSED", identity="updated identity"
    )
    assert result.ok is True
    assert result.constitution.identity == "updated identity"
    # untouched fields inherit prior values
    assert result.constitution.central_question.startswith("Why does SAM2")


# --- R2.6 amendment outside paused state rejected ----------------------------
@pytest.mark.parametrize("status", ["RUNNING", "NEEDS_HUMAN", "COMPLETED"])
def test_amend_when_not_paused_rejected_preserves_original(conn, service, status) -> None:
    service.create_constitution(PROJECT, **_valid_kwargs())
    result = service.amend_constitution(
        PROJECT, session_status=status, identity="should not apply"
    )
    assert result.ok is False
    assert any(e.code == "session_not_paused" for e in result.errors)
    assert _const_count(conn) == 1  # original preserved, no new version
    assert service.active_constitution(PROJECT).identity != "should not apply"


# --- R2.7 amendment with empty field rejected, original preserved ------------
def test_amend_empty_required_field_rejected_preserves_original(conn, service) -> None:
    service.create_constitution(PROJECT, **_valid_kwargs())
    result = service.amend_constitution(
        PROJECT, session_status="PAUSED", central_question=""
    )
    assert result.ok is False
    assert any(e.field == "central_question" for e in result.errors)
    assert _const_count(conn) == 1  # R2.7 original unchanged
    assert service.effective_version(PROJECT) == 1


# --- create twice rejected (use amend) ---------------------------------------
def test_create_when_exists_rejected(conn, service) -> None:
    service.create_constitution(PROJECT, **_valid_kwargs())
    result = service.create_constitution(PROJECT, **_valid_kwargs())
    assert result.ok is False
    assert any(e.code == "already_exists" for e in result.errors)
    assert _const_count(conn) == 1


def test_amend_without_existing_rejected(service) -> None:
    result = service.amend_constitution(PROJECT, session_status="PAUSED", identity="x")
    assert result.ok is False
    assert any(e.code == "not_found" for e in result.errors)


# --- R2.4 resource_constraints non-GPU guardrail -----------------------------
def test_non_gpu_constraint_permits_only_non_gpu_work(service) -> None:
    service.create_constitution(
        PROJECT, **_valid_kwargs(resource_constraints=ResourceConstraint(allow_gpu=False))
    )
    const = service.active_constitution(PROJECT)
    assert ConstitutionService.gpu_allowed(const) is False
    assert ConstitutionService.is_work_permitted(const, "literature_search") is True
    assert ConstitutionService.is_work_permitted(const, "experiment_design") is True
    assert ConstitutionService.is_work_permitted(const, "gpu_task") is False  # R2.4


def test_gpu_allowed_constraint_permits_gpu_work(service) -> None:
    service.create_constitution(
        PROJECT, **_valid_kwargs(resource_constraints=ResourceConstraint(allow_gpu=True))
    )
    const = service.active_constitution(PROJECT)
    assert ConstitutionService.gpu_allowed(const) is True
    assert ConstitutionService.is_work_permitted(const, "gpu_task") is True


# --- R29.2 effective version is None before any constitution -----------------
def test_effective_version_none_before_create(service) -> None:
    assert service.effective_version(PROJECT) is None
    assert service.active_constitution(PROJECT) is None
