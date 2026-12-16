"""Project constitution configuration & versioning (spec task 11.2).

Implements Requirement 2 (项目宪法) and the versioning half of Requirement 29
(R29.1/R29.2) on top of the existing ``common.models.ProjectConstitution``
contract and the existing versioned ``constitutions`` table
(``PRIMARY KEY (project_id, version)``). This module **reuses** the persistence
connection and never recreates the schema.

Design stance (Requirement 2 / design.md 子系统 5):

* **Five required fields incl. protected fields** - a constitution must carry
  ``identity`` / ``central_question`` / ``claim_policy`` / ``priority`` /
  ``resource_constraints`` (R2.1) plus the protected fields ``primary_claim`` /
  ``publication_target`` / ``ethics_policy`` (R29.4). Any missing / empty field
  is rejected with a structured error and **nothing is persisted / mutated**
  (R2.2 create, R2.7 amend).
* **Versioned, monotonically increasing** - the initial constitution is
  ``version = 1``; an amendment writes ``version = latest + 1`` (R29.1). The
  versioned table is append-only at row granularity (each version a new row),
  so prior versions are preserved verbatim.
* **Paused-state amendments only** - the user may only modify a constitution
  while the Work_Session is paused; the new version takes effect from the next
  Cycle (R2.6). An amendment requested outside the paused state is rejected and
  the original constitution is preserved unchanged (R2.7 by extension).
* **resource_constraints = non-GPU work guardrails** - when
  ``resource_constraints.allow_gpu`` is ``False`` the injected constitution
  only permits non-GPU work (literature search / experiment design / code
  preparation / claim audit / outline writing) and forbids GPU tasks (R2.4);
  :meth:`ConstitutionService.permitted_work_categories` exposes that guardrail
  deterministically.
* **Every decision / event binds the effective version** -
  :meth:`ConstitutionService.effective_version` returns the version downstream
  decisions / events must bind (R29.2).

The repository (:class:`ConstitutionRepository`) owns row-level read/write
against the ``constitutions`` table; the service (:class:`ConstitutionService`)
owns validation and orchestrates all-or-nothing versioned writes.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from dual_ai_orchestrator.common.models import (
    ActorRef,
    ClaimPolicy,
    ConstitutionChangeRequest,
    ProjectConstitution,
    ResourceConstraint,
)

# ---------------------------------------------------------------------------
# Required-field set (R2.1 five fields + R29.4 protected fields)
# ---------------------------------------------------------------------------

#: The five plain-text fields a constitution must carry, all required and
#: non-empty. ``central_question`` is both required (R2.1) and protected
#: (R29.4); ``primary_claim`` / ``publication_target`` / ``ethics_policy`` are
#: protected fields the model also requires (R29.4 - "五字段必填校验（含受保护字段）").
REQUIRED_TEXT_FIELDS: tuple[str, ...] = (
    "identity",
    "central_question",
    "primary_claim",
    "publication_target",
    "ethics_policy",
)

#: Non-GPU work categories the Executor may perform when the constitution's
#: ``resource_constraints`` forbid GPU (R2.4).
NON_GPU_WORK_CATEGORIES: frozenset[str] = frozenset(
    {
        "literature_search",
        "experiment_design",
        "code_preparation",
        "claim_audit",
        "outline_writing",
    }
)

ErrorCode = Literal["missing", "invalid", "session_not_paused", "not_found", "already_exists"]


# ---------------------------------------------------------------------------
# Structured result / error contracts (no raw exceptions leak to the caller)
# ---------------------------------------------------------------------------


class ConstitutionFieldError(BaseModel):
    """A single structured validation error naming the offending field."""

    model_config = ConfigDict(frozen=True)

    field: str
    code: ErrorCode
    message: str


class ConstitutionResult(BaseModel):
    """Outcome of a constitution create / amend attempt.

    On success ``ok`` is ``True``, ``constitution`` / ``version`` are populated
    and the row has been persisted. On failure ``ok`` is ``False``, ``errors``
    is non-empty and **nothing was persisted / mutated** (R2.2 / R2.7).
    """

    model_config = ConfigDict(frozen=True)

    ok: bool
    constitution: ProjectConstitution | None = None
    version: int | None = None
    errors: tuple[ConstitutionFieldError, ...] = ()


# ---------------------------------------------------------------------------
# Repository: row-level persistence against the existing constitutions table
# ---------------------------------------------------------------------------


class ConstitutionRepository:
    """Read/write the versioned ``constitutions`` table; reuses a connection.

    The connection must already have the schema applied (via
    :func:`dual_ai_orchestrator.persistence.init_db`). This class never issues
    DDL - it does not recreate the schema.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def latest_version(self, project_id: str) -> int | None:
        """Return the highest persisted version for ``project_id`` or ``None``."""
        row = self._conn.execute(
            "SELECT MAX(version) AS v FROM constitutions WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        if row is None or row["v"] is None:
            return None
        return int(row["v"])

    def insert(
        self,
        project_id: str,
        constitution: ProjectConstitution,
        *,
        created_at: str | None = None,
    ) -> None:
        """Insert one fully-validated constitution version row.

        Complex fields (``claim_policy`` / ``priority`` / ``resource_constraints``)
        are serialized to JSON TEXT. The ``(project_id, version)`` primary key
        guarantees a version is never silently overwritten.
        """
        ts = created_at or datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO constitutions (
                project_id, version, identity, central_question, primary_claim,
                publication_target, ethics_policy, claim_policy, priority,
                resource_constraints, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                constitution.version,
                constitution.identity,
                constitution.central_question,
                constitution.primary_claim,
                constitution.publication_target,
                constitution.ethics_policy,
                constitution.claim_policy.model_dump_json(),
                json.dumps(constitution.priority),
                constitution.resource_constraints.model_dump_json(),
                ts,
            ),
        )
        self._conn.commit()

    def get(self, project_id: str, version: int) -> ProjectConstitution | None:
        """Fetch a specific constitution version, or ``None`` when absent."""
        row = self._conn.execute(
            """
            SELECT version, identity, central_question, primary_claim,
                   publication_target, ethics_policy, claim_policy, priority,
                   resource_constraints
            FROM constitutions WHERE project_id = ? AND version = ?
            """,
            (project_id, version),
        ).fetchone()
        if row is None:
            return None
        return _row_to_constitution(row)

    def get_latest(self, project_id: str) -> ProjectConstitution | None:
        """Fetch the highest-version constitution, or ``None`` when absent."""
        version = self.latest_version(project_id)
        if version is None:
            return None
        return self.get(project_id, version)


def _row_to_constitution(row: sqlite3.Row) -> ProjectConstitution:
    return ProjectConstitution(
        version=row["version"],
        identity=row["identity"],
        central_question=row["central_question"],
        primary_claim=row["primary_claim"],
        publication_target=row["publication_target"],
        ethics_policy=row["ethics_policy"],
        claim_policy=ClaimPolicy(**json.loads(row["claim_policy"])),
        priority=json.loads(row["priority"]),
        resource_constraints=ResourceConstraint(**json.loads(row["resource_constraints"])),
    )


# ---------------------------------------------------------------------------
# Validation helpers (pure; accumulate structured errors)
# ---------------------------------------------------------------------------

_UNSET: Any = object()


def _validate_text(
    value: Any, *, field: str, errors: list[ConstitutionFieldError]
) -> str | None:
    """Validate a required, non-empty text field, recording errors."""
    if value is None or (isinstance(value, str) and len(value) == 0):
        errors.append(
            ConstitutionFieldError(field=field, code="missing", message=f"{field} is required")
        )
        return None
    if not isinstance(value, str):
        errors.append(
            ConstitutionFieldError(field=field, code="invalid", message=f"{field} must be text")
        )
        return None
    return value


def _coerce_claim_policy(
    value: Any, errors: list[ConstitutionFieldError]
) -> ClaimPolicy | None:
    if value is None:
        errors.append(
            ConstitutionFieldError(
                field="claim_policy", code="missing", message="claim_policy is required"
            )
        )
        return None
    if isinstance(value, ClaimPolicy):
        return value
    if isinstance(value, dict):
        try:
            return ClaimPolicy(**value)
        except ValidationError:
            pass
    errors.append(
        ConstitutionFieldError(
            field="claim_policy", code="invalid", message="claim_policy is invalid"
        )
    )
    return None


def _coerce_resource_constraints(
    value: Any, errors: list[ConstitutionFieldError]
) -> ResourceConstraint | None:
    if value is None:
        errors.append(
            ConstitutionFieldError(
                field="resource_constraints",
                code="missing",
                message="resource_constraints is required",
            )
        )
        return None
    if isinstance(value, ResourceConstraint):
        return value
    if isinstance(value, dict):
        try:
            return ResourceConstraint(**value)
        except ValidationError:
            pass
    errors.append(
        ConstitutionFieldError(
            field="resource_constraints",
            code="invalid",
            message="resource_constraints is invalid",
        )
    )
    return None


def _validate_priority(
    value: Any, errors: list[ConstitutionFieldError]
) -> list[str] | None:
    if value is None:
        errors.append(
            ConstitutionFieldError(
                field="priority", code="missing", message="priority is required"
            )
        )
        return None
    if not isinstance(value, list) or len(value) == 0:
        errors.append(
            ConstitutionFieldError(
                field="priority",
                code="invalid" if not isinstance(value, list) else "missing",
                message="priority must be a non-empty list of strings",
            )
        )
        return None
    if any(not isinstance(item, str) or not item for item in value):
        errors.append(
            ConstitutionFieldError(
                field="priority",
                code="invalid",
                message="priority entries must be non-empty strings",
            )
        )
        return None
    return list(value)


# ---------------------------------------------------------------------------
# Service: validate then persist a versioned constitution (all-or-nothing)
# ---------------------------------------------------------------------------


class ConstitutionService:
    """Create / amend / inject project constitutions with versioning (Req 2/R29.1/R29.2).

    Wraps a :class:`ConstitutionRepository`. Validation runs entirely before any
    write, so a rejected request never persists a partial / invalid version and
    never mutates the existing one (R2.2 / R2.7).
    """

    def __init__(self, repository: ConstitutionRepository) -> None:
        self._repo = repository

    # -- creation (project bootstrap, version 1) ---------------------------
    def create_constitution(
        self,
        project_id: str,
        *,
        identity: Any,
        central_question: Any,
        primary_claim: Any,
        publication_target: Any,
        ethics_policy: Any,
        claim_policy: Any,
        priority: Any,
        resource_constraints: Any,
    ) -> ConstitutionResult:
        """Validate and persist the initial (version 1) constitution.

        On any validation failure the result's ``errors`` is non-empty and **no
        row is written** (R2.2). Rejects if a constitution already exists for the
        project (use :meth:`amend_constitution` to change it).
        """
        if self._repo.latest_version(project_id) is not None:
            return ConstitutionResult(
                ok=False,
                errors=(
                    ConstitutionFieldError(
                        field="project_id",
                        code="already_exists",
                        message="a constitution already exists; use amend_constitution",
                    ),
                ),
            )

        built = self._validate_and_build(
            version=1,
            identity=identity,
            central_question=central_question,
            primary_claim=primary_claim,
            publication_target=publication_target,
            ethics_policy=ethics_policy,
            claim_policy=claim_policy,
            priority=priority,
            resource_constraints=resource_constraints,
        )
        if isinstance(built, ConstitutionResult):  # validation failed
            return built

        self._repo.insert(project_id, built)
        return ConstitutionResult(ok=True, constitution=built, version=built.version)

    # -- amendment (paused-state user edit -> new version) -----------------
    def amend_constitution(
        self,
        project_id: str,
        *,
        session_status: str,
        identity: Any = _UNSET,
        central_question: Any = _UNSET,
        primary_claim: Any = _UNSET,
        publication_target: Any = _UNSET,
        ethics_policy: Any = _UNSET,
        claim_policy: Any = _UNSET,
        priority: Any = _UNSET,
        resource_constraints: Any = _UNSET,
    ) -> ConstitutionResult:
        """Amend the constitution while the Work_Session is paused (R2.6).

        Generates a new ``version = latest + 1`` that takes effect from the next
        Cycle. Fields left ``_UNSET`` inherit the current value; supplying a
        field that becomes empty / invalid rejects the whole amendment and
        preserves the existing constitution unchanged (R2.7). An amendment
        requested while the session is not paused is rejected (R2.6).
        """
        current = self._repo.get_latest(project_id)
        if current is None:
            return ConstitutionResult(
                ok=False,
                errors=(
                    ConstitutionFieldError(
                        field="project_id",
                        code="not_found",
                        message="no existing constitution to amend",
                    ),
                ),
            )

        if session_status != "PAUSED":
            # R2.6: modification only permitted while paused; preserve original.
            return ConstitutionResult(
                ok=False,
                errors=(
                    ConstitutionFieldError(
                        field="session_status",
                        code="session_not_paused",
                        message="constitution may only be modified while the session is paused",
                    ),
                ),
            )

        def pick(supplied: Any, existing: Any) -> Any:
            return existing if supplied is _UNSET else supplied

        built = self._validate_and_build(
            version=current.version + 1,
            identity=pick(identity, current.identity),
            central_question=pick(central_question, current.central_question),
            primary_claim=pick(primary_claim, current.primary_claim),
            publication_target=pick(publication_target, current.publication_target),
            ethics_policy=pick(ethics_policy, current.ethics_policy),
            claim_policy=pick(claim_policy, current.claim_policy),
            priority=pick(priority, current.priority),
            resource_constraints=pick(resource_constraints, current.resource_constraints),
        )
        if isinstance(built, ConstitutionResult):  # validation failed -> preserve original
            return built

        self._repo.insert(project_id, built)
        return ConstitutionResult(ok=True, constitution=built, version=built.version)

    # -- version binding (R29.1 / R29.2) -----------------------------------
    def effective_version(self, project_id: str) -> int | None:
        """Return the version downstream decisions / events must bind (R29.2).

        The latest persisted version is the effective one; an amendment made
        during a pause becomes effective from the next Cycle.
        """
        return self._repo.latest_version(project_id)

    def active_constitution(self, project_id: str) -> ProjectConstitution | None:
        """Return the currently effective constitution, or ``None``."""
        return self._repo.get_latest(project_id)

    # -- resource_constraints guardrail injection (R2.4) -------------------
    @staticmethod
    def gpu_allowed(constitution: ProjectConstitution) -> bool:
        """Whether the constitution's resource_constraints permit GPU work."""
        return constitution.resource_constraints.allow_gpu

    @staticmethod
    def permitted_work_categories(constitution: ProjectConstitution) -> frozenset[str]:
        """Non-GPU work guardrail for the injected constitution (R2.4).

        When ``resource_constraints.allow_gpu`` is ``False`` the Executor may
        only perform the non-GPU categories in :data:`NON_GPU_WORK_CATEGORIES`;
        otherwise GPU work is additionally permitted (signalled by including the
        sentinel ``"gpu_task"``).
        """
        if constitution.resource_constraints.allow_gpu:
            return NON_GPU_WORK_CATEGORIES | {"gpu_task"}
        return NON_GPU_WORK_CATEGORIES

    @classmethod
    def is_work_permitted(cls, constitution: ProjectConstitution, category: str) -> bool:
        """Whether a work ``category`` is permitted under resource_constraints."""
        return category in cls.permitted_work_categories(constitution)

    # -- internal: validate all fields and build a ProjectConstitution -----
    def _validate_and_build(
        self,
        *,
        version: int,
        identity: Any,
        central_question: Any,
        primary_claim: Any,
        publication_target: Any,
        ethics_policy: Any,
        claim_policy: Any,
        priority: Any,
        resource_constraints: Any,
    ) -> ProjectConstitution | ConstitutionResult:
        """Validate every field; return a built constitution or a failed result."""
        errors: list[ConstitutionFieldError] = []

        texts = {
            "identity": identity,
            "central_question": central_question,
            "primary_claim": primary_claim,
            "publication_target": publication_target,
            "ethics_policy": ethics_policy,
        }
        validated_text: dict[str, str | None] = {
            name: _validate_text(value, field=name, errors=errors)
            for name, value in texts.items()
        }

        cp = _coerce_claim_policy(claim_policy, errors)
        rc = _coerce_resource_constraints(resource_constraints, errors)
        prio = _validate_priority(priority, errors)

        if errors:
            return ConstitutionResult(ok=False, errors=tuple(errors))

        assert cp is not None and rc is not None and prio is not None
        return ProjectConstitution(
            version=version,
            identity=validated_text["identity"],  # type: ignore[arg-type]
            central_question=validated_text["central_question"],  # type: ignore[arg-type]
            primary_claim=validated_text["primary_claim"],  # type: ignore[arg-type]
            publication_target=validated_text["publication_target"],  # type: ignore[arg-type]
            ethics_policy=validated_text["ethics_policy"],  # type: ignore[arg-type]
            claim_policy=cp,
            priority=prio,
            resource_constraints=rc,
        )


# ---------------------------------------------------------------------------
# Constitution change-request repository (row I/O for Req 29 CCR flow)
# ---------------------------------------------------------------------------


class ConstitutionChangeRequestRepository:
    """Read/write the ``constitution_change_requests`` table (R29.3).

    Row-level persistence for :class:`ConstitutionChangeRequest`. The
    deterministic classification / interception / approval logic lives in the
    control-plane ``ConstitutionManager``; this class only stores and retrieves
    rows. ``target_fields`` and ``proposed_by`` are serialized to JSON TEXT.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def insert(
        self, ccr: ConstitutionChangeRequest, *, created_at: str | None = None
    ) -> None:
        ts = created_at or datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO constitution_change_requests (
                ccr_id, project_id, target_fields, change_type, proposed_by,
                approval, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ccr.ccr_id,
                ccr.project_id,
                json.dumps(ccr.target_fields),
                ccr.change_type,
                ccr.proposed_by.model_dump_json(),
                ccr.approval,
                ts,
            ),
        )
        self._conn.commit()

    def set_approval(self, ccr_id: str, approval: str) -> None:
        """Update the approval status of an existing change request."""
        self._conn.execute(
            "UPDATE constitution_change_requests SET approval = ? WHERE ccr_id = ?",
            (approval, ccr_id),
        )
        self._conn.commit()

    def get(self, ccr_id: str) -> ConstitutionChangeRequest | None:
        row = self._conn.execute(
            """
            SELECT ccr_id, project_id, target_fields, change_type, proposed_by, approval
            FROM constitution_change_requests WHERE ccr_id = ?
            """,
            (ccr_id,),
        ).fetchone()
        if row is None:
            return None
        return ConstitutionChangeRequest(
            ccr_id=row["ccr_id"],
            project_id=row["project_id"],
            target_fields=json.loads(row["target_fields"]),
            change_type=row["change_type"],
            proposed_by=ActorRef(**json.loads(row["proposed_by"])),
            approval=row["approval"],
        )


__all__ = [
    "REQUIRED_TEXT_FIELDS",
    "NON_GPU_WORK_CATEGORIES",
    "ConstitutionFieldError",
    "ConstitutionResult",
    "ConstitutionRepository",
    "ConstitutionService",
    "ConstitutionChangeRequestRepository",
]
