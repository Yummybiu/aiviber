"""Project creation, configuration validation and persistence (spec task 11.1).

Implements Requirement 1 (项目创建与配置) end to end on top of the existing
``common.models.Project`` contract and the existing ``projects`` table - this
module **reuses** the persistence connection and never recreates the schema.

Design stance (Requirement 1 / design.md "决策 1/2"):

* **Validation is structured, never a raw exception to the caller.**
  :meth:`ProjectService.create_project` returns a :class:`ProjectCreateResult`
  whose ``errors`` list names every missing / invalid field with a stable
  machine-readable ``code``. On *any* validation failure the service rejects the
  request and **persists nothing** (R1.2 / R1.7 / R1.8 - reject and do not
  create / do not mutate persisted state).
* **Predefined artifact-type set** is a module-level constant
  (:data:`PREDEFINED_ARTIFACT_TYPES`); an artifact type outside it is rejected
  (R1.8).
* **Iteration_Limit** defaults to ``20`` when unspecified (R1.4); a non-integer
  or out-of-[1, 100] value is rejected and the original value is preserved
  (R1.3 / R1.7).
* **Executor / Supervisor / Verifier** backends may be specified separately
  (R1.5). Executor and Supervisor must not be the *same model instance*
  (R1.6). When no Verifier backend is given, the Verifier runs on the
  Supervisor backend but in an independent memoryless review session - surfaced
  at the metadata level by :meth:`ProjectService.resolve_verifier_config` /
  :class:`VerifierConfig` (R1.9).

The repository (:class:`ProjectRepository`) owns only the row-level read/write
against the ``projects`` table; the service (:class:`ProjectService`) owns
validation and orchestrates a single all-or-nothing insert.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from dual_ai_orchestrator.common.models import Project, ProviderRef

# ---------------------------------------------------------------------------
# Predefined artifact-type set (R1.8)
# ---------------------------------------------------------------------------

#: The platform's predefined artifact types. An ``artifact_type`` outside this
#: set is rejected at creation time (R1.8). These mirror the research artifacts
#: named throughout the spec glossary (claim tree, literature table, experiment
#: plan, paper draft, ...).
PREDEFINED_ARTIFACT_TYPES: frozenset[str] = frozenset(
    {
        "claim_tree",
        "literature_review",
        "experiment_plan",
        "paper_draft",
        "code_repository",
        "outline",
        "dataset_card",
    }
)

# Sentinel distinguishing "iteration_limit not provided" (-> default 20, R1.4)
# from an explicitly provided value (which must validate, R1.3 / R1.7).
_UNSET: Any = object()

ErrorCode = Literal[
    "missing",
    "out_of_range",
    "invalid",
    "not_in_predefined_set",
    "duplicate_model_instance",
]


# ---------------------------------------------------------------------------
# Structured result / error contracts (no raw exceptions leak to the caller)
# ---------------------------------------------------------------------------


class ProjectFieldError(BaseModel):
    """A single structured validation error naming the offending field.

    ``code`` is a stable, machine-readable reason so upstream layers can react
    without parsing prose; ``message`` is a human-readable explanation.
    """

    model_config = ConfigDict(frozen=True)

    field: str
    code: ErrorCode
    message: str


class VerifierConfig(BaseModel):
    """Resolved, effective Verifier backend configuration (R1.5 / R1.9).

    The Verifier always runs as an *independent memoryless review session*
    (``stateless=True``); see R3.5 / R9.3 / R30. When the user does not specify
    a dedicated Verifier backend, ``uses_supervisor_backend`` is ``True`` and
    ``provider`` mirrors the Supervisor backend (R1.9).
    """

    model_config = ConfigDict(frozen=True)

    provider: ProviderRef
    stateless: bool = True
    uses_supervisor_backend: bool


class ProjectCreateResult(BaseModel):
    """Outcome of a project-creation attempt.

    On success ``ok`` is ``True``, ``project`` / ``project_id`` are populated
    and the row has been persisted. On failure ``ok`` is ``False``,
    ``errors`` is non-empty and **nothing was persisted**.
    """

    model_config = ConfigDict(frozen=True)

    ok: bool
    project: Project | None = None
    project_id: str | None = None
    verifier_config: VerifierConfig | None = None
    errors: tuple[ProjectFieldError, ...] = ()


# ---------------------------------------------------------------------------
# Repository: row-level persistence against the existing projects table
# ---------------------------------------------------------------------------


class ProjectRepository:
    """Read/write the ``projects`` table; reuses an existing connection.

    The connection must already have the schema applied (via
    :func:`dual_ai_orchestrator.persistence.init_db`). This class never issues
    DDL - it does not recreate the schema.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def exists(self, project_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM projects WHERE project_id = ?", (project_id,)
        ).fetchone()
        return row is not None

    def insert(self, project: Project, *, created_at: str | None = None) -> None:
        """Insert a fully-validated :class:`Project` row.

        Provider references are serialized to JSON TEXT; ``verifier_provider``
        is stored as ``NULL`` when unspecified (its ``None`` means "run on the
        Supervisor backend in a memoryless session", R1.9).
        """
        ts = created_at or datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO projects (
                project_id, goal, field, artifact_type, iteration_limit,
                executor_provider, supervisor_provider, verifier_provider, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project.project_id,
                project.goal,
                project.field,
                project.artifact_type,
                project.iteration_limit,
                project.executor_provider.model_dump_json(),
                project.supervisor_provider.model_dump_json(),
                project.verifier_provider.model_dump_json()
                if project.verifier_provider is not None
                else None,
                ts,
            ),
        )
        self._conn.commit()

    def get(self, project_id: str) -> Project | None:
        row = self._conn.execute(
            """
            SELECT project_id, goal, field, artifact_type, iteration_limit,
                   executor_provider, supervisor_provider, verifier_provider
            FROM projects WHERE project_id = ?
            """,
            (project_id,),
        ).fetchone()
        if row is None:
            return None
        verifier = row["verifier_provider"]
        return Project(
            project_id=row["project_id"],
            goal=row["goal"],
            field=row["field"],
            artifact_type=row["artifact_type"],
            iteration_limit=row["iteration_limit"],
            executor_provider=ProviderRef(**json.loads(row["executor_provider"])),
            supervisor_provider=ProviderRef(**json.loads(row["supervisor_provider"])),
            verifier_provider=ProviderRef(**json.loads(verifier)) if verifier else None,
        )


# ---------------------------------------------------------------------------
# Validation helpers (pure; accumulate structured errors)
# ---------------------------------------------------------------------------


def _coerce_provider(value: Any) -> ProviderRef | None:
    """Coerce a ProviderRef / mapping into a valid ProviderRef, else ``None``."""
    if isinstance(value, ProviderRef):
        return value
    if isinstance(value, dict):
        try:
            return ProviderRef(**value)
        except ValidationError:
            return None
    return None


def _validate_text(
    value: Any, *, field: str, max_len: int, errors: list[ProjectFieldError]
) -> str | None:
    """Validate a required 1..max_len text field, recording errors."""
    if value is None or (isinstance(value, str) and len(value) == 0):
        errors.append(
            ProjectFieldError(field=field, code="missing", message=f"{field} is required")
        )
        return None
    if not isinstance(value, str):
        errors.append(
            ProjectFieldError(field=field, code="invalid", message=f"{field} must be text")
        )
        return None
    if len(value) > max_len:
        errors.append(
            ProjectFieldError(
                field=field,
                code="out_of_range",
                message=f"{field} must be 1-{max_len} characters",
            )
        )
        return None
    return value


def _validate_iteration_limit(
    value: Any, errors: list[ProjectFieldError]
) -> int | None:
    """Validate Iteration_Limit; ``_UNSET`` -> default 20 (R1.4)."""
    if value is _UNSET or value is None:
        return 20  # R1.4 default
    # bool is an int subclass - reject it as a non-integer (R1.7).
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(
            ProjectFieldError(
                field="iteration_limit",
                code="invalid",
                message="iteration_limit must be an integer",
            )
        )
        return None
    if not (1 <= value <= 100):
        errors.append(
            ProjectFieldError(
                field="iteration_limit",
                code="out_of_range",
                message="iteration_limit must be in 1-100",
            )
        )
        return None
    return value


# ---------------------------------------------------------------------------
# Service: validate then persist (all-or-nothing)
# ---------------------------------------------------------------------------


class ProjectService:
    """Create and configure projects with structured validation (Requirement 1).

    Wraps a :class:`ProjectRepository`. Validation runs entirely before any
    write, so a rejected request never persists a partial / invalid row
    (R1.2 / R1.7 / R1.8).
    """

    def __init__(self, repository: ProjectRepository) -> None:
        self._repo = repository

    # -- creation ----------------------------------------------------------
    def create_project(
        self,
        *,
        goal: Any,
        field: Any,
        artifact_type: Any,
        executor_provider: Any,
        supervisor_provider: Any,
        verifier_provider: Any = None,
        iteration_limit: Any = _UNSET,
        project_id: str | None = None,
    ) -> ProjectCreateResult:
        """Validate a creation request and, if valid, persist a new Project.

        Returns a :class:`ProjectCreateResult`. On any validation failure the
        result's ``errors`` is non-empty and **no row is written** (R1.2).
        """
        errors: list[ProjectFieldError] = []

        goal_v = _validate_text(goal, field="goal", max_len=2000, errors=errors)  # R1.1
        field_v = _validate_text(field, field="field", max_len=500, errors=errors)  # R1.1
        limit_v = _validate_iteration_limit(iteration_limit, errors)  # R1.3/R1.4/R1.7

        # artifact_type: required (R1.2) and member of predefined set (R1.8).
        artifact_v: str | None = None
        if artifact_type is None or (isinstance(artifact_type, str) and not artifact_type):
            errors.append(
                ProjectFieldError(
                    field="artifact_type", code="missing", message="artifact_type is required"
                )
            )
        elif not isinstance(artifact_type, str) or artifact_type not in PREDEFINED_ARTIFACT_TYPES:
            errors.append(
                ProjectFieldError(
                    field="artifact_type",
                    code="not_in_predefined_set",
                    message="artifact_type is not in the predefined artifact-type set",
                )
            )
        else:
            artifact_v = artifact_type

        # Providers (R1.5 / R1.6).
        exec_ref = _coerce_provider(executor_provider)
        if exec_ref is None:
            errors.append(
                ProjectFieldError(
                    field="executor_provider",
                    code="missing" if executor_provider is None else "invalid",
                    message="executor_provider must be a valid provider/model reference",
                )
            )
        sup_ref = _coerce_provider(supervisor_provider)
        if sup_ref is None:
            errors.append(
                ProjectFieldError(
                    field="supervisor_provider",
                    code="missing" if supervisor_provider is None else "invalid",
                    message="supervisor_provider must be a valid provider/model reference",
                )
            )

        # Verifier is optional (R1.9); if provided it must be valid.
        verifier_ref: ProviderRef | None = None
        if verifier_provider is not None:
            verifier_ref = _coerce_provider(verifier_provider)
            if verifier_ref is None:
                errors.append(
                    ProjectFieldError(
                        field="verifier_provider",
                        code="invalid",
                        message="verifier_provider must be a valid provider/model reference",
                    )
                )

        # R1.6: Executor and Supervisor must not be the same model instance.
        if exec_ref is not None and sup_ref is not None and exec_ref == sup_ref:
            errors.append(
                ProjectFieldError(
                    field="supervisor_provider",
                    code="duplicate_model_instance",
                    message=(
                        "Executor and Supervisor must use two different model instances; "
                        "please specify two distinct model instances"
                    ),
                )
            )

        if errors:
            # Reject; persist nothing (R1.2 / R1.7 / R1.8).
            return ProjectCreateResult(ok=False, errors=tuple(errors))

        assert goal_v is not None and field_v is not None and artifact_v is not None
        assert limit_v is not None and exec_ref is not None and sup_ref is not None

        project = Project(
            project_id=project_id or uuid.uuid4().hex,
            goal=goal_v,
            field=field_v,
            artifact_type=artifact_v,
            iteration_limit=limit_v,
            executor_provider=exec_ref,
            supervisor_provider=sup_ref,
            verifier_provider=verifier_ref,
        )
        self._repo.insert(project)  # R1.1 persist and return unique id
        return ProjectCreateResult(
            ok=True,
            project=project,
            project_id=project.project_id,
            verifier_config=self.resolve_verifier_config(project),
        )

    # -- verifier resolution (R1.9) ---------------------------------------
    @staticmethod
    def resolve_verifier_config(project: Project) -> VerifierConfig:
        """Resolve the effective Verifier backend (R1.5 / R1.9).

        When ``project.verifier_provider`` is ``None`` the Verifier runs on the
        Supervisor backend in an independent memoryless session; the returned
        config marks ``uses_supervisor_backend=True`` and ``stateless=True``.
        """
        if project.verifier_provider is not None:
            return VerifierConfig(
                provider=project.verifier_provider,
                stateless=True,
                uses_supervisor_backend=False,
            )
        return VerifierConfig(
            provider=project.supervisor_provider,
            stateless=True,
            uses_supervisor_backend=True,
        )


__all__ = [
    "PREDEFINED_ARTIFACT_TYPES",
    "ProjectFieldError",
    "VerifierConfig",
    "ProjectCreateResult",
    "ProjectRepository",
    "ProjectService",
]
