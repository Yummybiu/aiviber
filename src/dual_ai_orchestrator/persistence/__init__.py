"""Persistence layer.

SQLite (WAL) backed single append-only ``events`` table plus four read-only
Ledger projections, atomic checkpoints and the three-phase outbox.

Public surface (spec task 2.1):

* :func:`connect` / :func:`init_db` / :func:`apply_schema` - configured SQLite
  connections (WAL + foreign keys) and idempotent schema creation.
* :data:`SCHEMA_SQL` and the ``*_NAMES`` introspection tuples from
  :mod:`dual_ai_orchestrator.persistence.schema`.

Concrete repositories (EventStore, LedgerProjection, ...) are added by later
tasks.
"""

from dual_ai_orchestrator.persistence.database import (
    DEFAULT_DB_PATH,
    apply_schema,
    connect,
    init_db,
)
from dual_ai_orchestrator.persistence.schema import (
    INDEX_NAMES,
    SCHEMA_SQL,
    TABLE_NAMES,
    TRIGGER_NAMES,
    VIEW_NAMES,
)

__all__ = [
    "connect",
    "init_db",
    "apply_schema",
    "DEFAULT_DB_PATH",
    "SCHEMA_SQL",
    "TABLE_NAMES",
    "INDEX_NAMES",
    "VIEW_NAMES",
    "TRIGGER_NAMES",
]

# --- spec task 11.1: project creation/configuration validation & persistence -
from dual_ai_orchestrator.persistence.project_repository import (  # noqa: E402
    PREDEFINED_ARTIFACT_TYPES,
    ProjectCreateResult,
    ProjectFieldError,
    ProjectRepository,
    ProjectService,
    VerifierConfig,
)

__all__ += [
    "PREDEFINED_ARTIFACT_TYPES",
    "ProjectFieldError",
    "VerifierConfig",
    "ProjectCreateResult",
    "ProjectRepository",
    "ProjectService",
]

# --- spec task 11.2: project constitution config & versioning ----------------
from dual_ai_orchestrator.persistence.constitution_repository import (  # noqa: E402
    NON_GPU_WORK_CATEGORIES,
    REQUIRED_TEXT_FIELDS,
    ConstitutionChangeRequestRepository,
    ConstitutionFieldError,
    ConstitutionRepository,
    ConstitutionResult,
    ConstitutionService,
)

__all__ += [
    "REQUIRED_TEXT_FIELDS",
    "NON_GPU_WORK_CATEGORIES",
    "ConstitutionFieldError",
    "ConstitutionResult",
    "ConstitutionRepository",
    "ConstitutionService",
    "ConstitutionChangeRequestRepository",
]

# --- task 2.2: append-only EventStore exports --------------------------------
from dual_ai_orchestrator.persistence.event_store import (  # noqa: E402
    EventStore,
    EventWriteError,
)

__all__ += ["EventStore", "EventWriteError"]

# --- task 2.4: four read-only Ledger projections + provenance traces ---------
from dual_ai_orchestrator.persistence.ledger_projection import (  # noqa: E402
    LEDGER_EVENT_TYPES,
    LedgerEntry,
    LedgerProjection,
    LedgerType,
    StateProvenance,
)

__all__ += [
    "LedgerProjection",
    "LedgerType",
    "LedgerEntry",
    "StateProvenance",
    "LEDGER_EVENT_TYPES",
]

# --- task 21.1: versioned Artifact persistence -------------------------------
from dual_ai_orchestrator.persistence.artifact_repository import (  # noqa: E402
    ArtifactRepository,
    ArtifactSaveError,
)

__all__ += ["ArtifactRepository", "ArtifactSaveError"]

# --- task 21.3: artifact export + format validation --------------------------
from dual_ai_orchestrator.persistence.artifact_export import (  # noqa: E402
    SUPPORTED_EXPORT_FORMATS,
    ArtifactExporter,
    ArtifactExportError,
    ArtifactNotFoundError,
    ExportResult,
    UnsupportedExportFormatError,
)

__all__ += [
    "SUPPORTED_EXPORT_FORMATS",
    "ArtifactExporter",
    "ExportResult",
    "ArtifactExportError",
    "ArtifactNotFoundError",
    "UnsupportedExportFormatError",
]

# --- task 3.1: atomic checkpoint write + crash-recovery read exports ---------
from dual_ai_orchestrator.persistence.checkpoint_store import (  # noqa: E402
    CheckpointStore,
    CheckpointWriteError,
    RecoveryResult,
    RunLogEntry,
)

__all__ += ["CheckpointStore", "CheckpointWriteError", "RecoveryResult", "RunLogEntry"]

# --- tasks 20.1 / 20.2: Run_Log time-series, progress info & retrieval -------
from dual_ai_orchestrator.persistence.run_log import (  # noqa: E402
    ENTRY_CYCLE,
    ENTRY_DECISION_REQUEST,
    ENTRY_FAULT_EVENT,
    ENTRY_HALLUCINATION_FLAG,
    ENTRY_STATE_CHANGE,
    ENTRY_SUPERVISOR_DECISION,
    ProgressInfo,
    RunLog,
    RunLogWriteError,
)

__all__ += [
    "RunLog",
    "RunLogWriteError",
    "ProgressInfo",
    "ENTRY_CYCLE",
    "ENTRY_DECISION_REQUEST",
    "ENTRY_SUPERVISOR_DECISION",
    "ENTRY_HALLUCINATION_FLAG",
    "ENTRY_FAULT_EVENT",
    "ENTRY_STATE_CHANGE",
]
