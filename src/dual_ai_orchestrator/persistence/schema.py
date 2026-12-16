"""SQLite schema for the orchestrator persistence layer (spec task 2.1).

This module is the single source of truth for the on-disk schema. It mirrors the
``SQLite 表设计`` section of ``design.md`` verbatim in structure, with two
deliberate hardening additions required by the task:

* Every ``CREATE TABLE`` / ``CREATE INDEX`` / ``CREATE VIEW`` uses
  ``IF NOT EXISTS`` so :func:`apply_schema` is fully idempotent.
* The unified append-only ``events`` table is the *only* writable state-sink.
  Its immutability (R33.3) is enforced load-bearing by SQLite ``BEFORE UPDATE``
  / ``BEFORE DELETE`` triggers that ``RAISE(ABORT, ...)``. Corrections must be
  appended as new ``CORRECTION_APPENDED`` events, never by mutating history.

The four Ledger tables are *not* writable tables; they are read-only ``VIEW``
projections over ``events`` filtered by ``event_type`` (R33.4 / R19.8).
"""

from __future__ import annotations

# --- Projects & constitutions ------------------------------------------------
_PROJECTS = """
CREATE TABLE IF NOT EXISTS projects (
  project_id TEXT PRIMARY KEY, goal TEXT NOT NULL, field TEXT NOT NULL,
  artifact_type TEXT NOT NULL, iteration_limit INTEGER NOT NULL DEFAULT 20,
  executor_provider TEXT NOT NULL, supervisor_provider TEXT NOT NULL,
  verifier_provider TEXT, created_at TEXT NOT NULL
);
"""

_CONSTITUTIONS = """
CREATE TABLE IF NOT EXISTS constitutions (
  project_id TEXT NOT NULL, version INTEGER NOT NULL,
  identity TEXT NOT NULL, central_question TEXT NOT NULL,
  primary_claim TEXT NOT NULL, publication_target TEXT NOT NULL, ethics_policy TEXT NOT NULL,
  claim_policy TEXT NOT NULL, priority TEXT NOT NULL, resource_constraints TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (project_id, version)          -- R2.6/R29.1 versioned (incl. protected fields)
);
"""

_CONSTITUTION_CHANGE_REQUESTS = """
CREATE TABLE IF NOT EXISTS constitution_change_requests (   -- R29.3
  ccr_id TEXT PRIMARY KEY, project_id TEXT NOT NULL,
  target_fields TEXT NOT NULL, change_type TEXT NOT NULL,
  proposed_by TEXT NOT NULL, approval TEXT NOT NULL DEFAULT 'pending',
  created_at TEXT NOT NULL
);
"""

# --- Sessions & cycles -------------------------------------------------------
_WORK_SESSIONS = """
CREATE TABLE IF NOT EXISTS work_sessions (
  session_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, status TEXT NOT NULL,
  completed_cycles INTEGER NOT NULL DEFAULT 0, iteration_limit INTEGER NOT NULL,
  updated_at TEXT NOT NULL
);
"""

_CYCLES = """
CREATE TABLE IF NOT EXISTS cycles (
  cycle_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
  decision_request TEXT, supervisor_decision TEXT, created_at TEXT NOT NULL,
  UNIQUE(session_id, seq)
);
"""

# --- Tasks (idempotency + side-effect class) --------------------------------
_TASKS = """
CREATE TABLE IF NOT EXISTS tasks (
  task_id TEXT NOT NULL, attempt_id TEXT NOT NULL,
  idempotency_key TEXT NOT NULL, side_effect_level TEXT NOT NULL,
  side_effect_class TEXT NOT NULL,            -- R15.1/R26 three-tier semantics
  checkpoint_before_execution TEXT, result_hash TEXT, state TEXT NOT NULL,
  PRIMARY KEY (task_id, attempt_id)
);
"""

_UX_SIDE_EFFECT_ONCE = """
CREATE UNIQUE INDEX IF NOT EXISTS ux_side_effect_once   -- R26.3 idempotent ext effect at-most-once
  ON tasks(idempotency_key) WHERE result_hash IS NOT NULL;
"""

# --- Three-phase outbox (Intent -> Dispatch -> Reconcile, R26.4/R26.5/R26.6) -
_SIDE_EFFECT_OUTBOX = """
CREATE TABLE IF NOT EXISTS side_effect_outbox (
  idempotency_key TEXT PRIMARY KEY, task_id TEXT NOT NULL,
  side_effect_class TEXT NOT NULL,
  phase TEXT NOT NULL,             -- INTENT | DISPATCHED | RECONCILED | AMBIGUOUS | RELEASED
  result_hash TEXT,
  created_at TEXT NOT NULL, dispatched_at TEXT, reconciled_at TEXT
);
"""

# --- Leases & fencing tokens (Req 28) ---------------------------------------
_LEASES = """
CREATE TABLE IF NOT EXISTS leases (
  lease_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, worker_id TEXT NOT NULL,
  lease_expire_at TEXT NOT NULL, fencing_token INTEGER NOT NULL,
  active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
);
"""

_UX_ONE_ACTIVE_LEASE = """
-- R28.2 at most one active lease per task at any time
CREATE UNIQUE INDEX IF NOT EXISTS ux_one_active_lease ON leases(task_id) WHERE active = 1;
"""

_IX_LEASE_TOKEN = """
-- R28.6 fencing_token strictly monotonic per task (issue = max+1)
CREATE INDEX IF NOT EXISTS ix_lease_token ON leases(task_id, fencing_token);
"""

# --- Budget reservations (Req 27) -------------------------------------------
_BUDGET_RESERVATIONS = """
CREATE TABLE IF NOT EXISTS budget_reservations (
  reservation_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, task_id TEXT NOT NULL,
  provider TEXT NOT NULL, model TEXT NOT NULL,
  estimated_upper_bound REAL NOT NULL, actual_cost REAL,
  status TEXT NOT NULL DEFAULT 'reserved',    -- reserved|committed|released|failed
  created_at TEXT NOT NULL, settled_at TEXT
);
-- R27.2 invariant SUM(reserved)+committed <= hard_budget enforced in-txn by app layer
"""

# --- Unified append-only event stream (Req 33) - the only writable state sink -
_EVENTS = """
CREATE TABLE IF NOT EXISTS events (
  event_id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  task_id TEXT,
  event_type TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at TEXT NOT NULL,                    -- millisecond precision
  actor_type TEXT NOT NULL,                    -- executor|supervisor|verifier|control_plane|human
  actor_id TEXT NOT NULL,
  constitution_version INTEGER NOT NULL,       -- R29.2 binds effective version
  correlation_id TEXT NOT NULL,
  causation_id TEXT                            -- R33.5 causal predecessor
);
"""

_IX_EVENTS_TYPE = (
    "CREATE INDEX IF NOT EXISTS ix_events_type ON events(event_type, created_at);"
)
_IX_EVENTS_TASK = "CREATE INDEX IF NOT EXISTS ix_events_task ON events(task_id);"
_IX_EVENTS_CORR = "CREATE INDEX IF NOT EXISTS ix_events_corr ON events(correlation_id);"

# R33.3 immutability: events is append-only. INSERT only; UPDATE/DELETE forbidden.
# This is the load-bearing guarantee for R33.3 - enforced by triggers so that any
# attempt to rewrite history aborts the transaction. Corrections must be appended
# as new CORRECTION_APPENDED events.
_TRG_EVENTS_NO_UPDATE = """
CREATE TRIGGER IF NOT EXISTS trg_events_no_update
BEFORE UPDATE ON events
BEGIN
  SELECT RAISE(ABORT, 'events is append-only (R33.3): UPDATE forbidden; append a CORRECTION_APPENDED event');
END;
"""

_TRG_EVENTS_NO_DELETE = """
CREATE TRIGGER IF NOT EXISTS trg_events_no_delete
BEFORE DELETE ON events
BEGIN
  SELECT RAISE(ABORT, 'events is append-only (R33.3): DELETE forbidden; append a CORRECTION_APPENDED event');
END;
"""

# --- Four Ledger projections: read-only views over events (R33.4 / R19.8) ----
_DECISION_LEDGER = """
CREATE VIEW IF NOT EXISTS decision_ledger AS
  SELECT event_id, task_id, payload_json, created_at, actor_id, constitution_version, causation_id
  FROM events WHERE event_type IN
  ('DECISION_REQUESTED','DECISION_APPROVED','EVIDENCE_REQUIRED','HUMAN_ESCALATED','CORRECTION_APPENDED',
   'HALLUCINATION_FLAGGED','DEADLOCK_DETECTED','DEADLOCK_RESOLVED');
"""

_EXPERIMENT_LEDGER = """
CREATE VIEW IF NOT EXISTS experiment_ledger AS
  SELECT event_id, task_id, payload_json, created_at, causation_id
  FROM events WHERE event_type IN ('EXPERIMENT_STARTED','EXPERIMENT_COMPLETED');
"""

_INCIDENT_LEDGER = """
CREATE VIEW IF NOT EXISTS incident_ledger AS
  SELECT event_id, task_id, payload_json, created_at, causation_id
  FROM events WHERE event_type IN ('INCIDENT_CREATED','INCIDENT_RESOLVED','INCIDENT_DUPLICATE_SUPPRESSED','LEASE_EXPIRED',
   'DEADLOCK_DETECTED','DEADLOCK_RESOLVED');
"""

_COST_LEDGER = """
CREATE VIEW IF NOT EXISTS cost_ledger AS
  SELECT event_id, task_id, payload_json, created_at
  FROM events WHERE event_type IN ('MODEL_CALL_RESERVED','MODEL_CALL_SETTLED','BUDGET_THRESHOLD_CROSSED','MODEL_ROUTED');
"""

# --- Content typing (Req 32) -------------------------------------------------
_TYPED_CONTENT = """
CREATE TABLE IF NOT EXISTS typed_content (
  content_id TEXT PRIMARY KEY, source TEXT NOT NULL,
  content_type TEXT NOT NULL,                  -- R32.1 five classes; external => Untrusted_External_Content
  body TEXT NOT NULL, created_at TEXT NOT NULL
);
"""

# --- Run log (millisecond timestamps) ---------------------------------------
_RUN_LOG = """
CREATE TABLE IF NOT EXISTS run_log (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
  role_source TEXT, entry_type TEXT, content TEXT,
  prev_state TEXT, new_state TEXT, ts_ms TEXT NOT NULL   -- R22.1/R22.4
);
"""

# --- Artifacts & versions ----------------------------------------------------
_ARTIFACTS = """
CREATE TABLE IF NOT EXISTS artifacts (
  artifact_id TEXT NOT NULL, version INTEGER NOT NULL, cycle_seq INTEGER,
  content TEXT NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY (artifact_id, version)          -- R23.1/R23.2 retain >=50 versions
);
"""

# --- Checkpoints (atomic) ----------------------------------------------------
_CHECKPOINTS = """
CREATE TABLE IF NOT EXISTS checkpoints (
  checkpoint_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
  cycle_seq INTEGER NOT NULL, snapshot TEXT NOT NULL,   -- serialized state snapshot
  created_at TEXT NOT NULL, is_complete INTEGER NOT NULL  -- R24 all-or-nothing
);
"""

# Ordered list of every DDL statement. Order matters: tables before the
# indexes/triggers/views that reference them.
_DDL_STATEMENTS: tuple[str, ...] = (
    _PROJECTS,
    _CONSTITUTIONS,
    _CONSTITUTION_CHANGE_REQUESTS,
    _WORK_SESSIONS,
    _CYCLES,
    _TASKS,
    _UX_SIDE_EFFECT_ONCE,
    _SIDE_EFFECT_OUTBOX,
    _LEASES,
    _UX_ONE_ACTIVE_LEASE,
    _IX_LEASE_TOKEN,
    _BUDGET_RESERVATIONS,
    _EVENTS,
    _IX_EVENTS_TYPE,
    _IX_EVENTS_TASK,
    _IX_EVENTS_CORR,
    _TRG_EVENTS_NO_UPDATE,
    _TRG_EVENTS_NO_DELETE,
    _DECISION_LEDGER,
    _EXPERIMENT_LEDGER,
    _INCIDENT_LEDGER,
    _COST_LEDGER,
    _TYPED_CONTENT,
    _RUN_LOG,
    _ARTIFACTS,
    _CHECKPOINTS,
)

# Single idempotent script that creates the full schema.
SCHEMA_SQL: str = "\n".join(stmt.strip() for stmt in _DDL_STATEMENTS) + "\n"

# Introspection helpers used by tests and tooling.
TABLE_NAMES: tuple[str, ...] = (
    "projects",
    "constitutions",
    "constitution_change_requests",
    "work_sessions",
    "cycles",
    "tasks",
    "side_effect_outbox",
    "leases",
    "budget_reservations",
    "events",
    "typed_content",
    "run_log",
    "artifacts",
    "checkpoints",
)

INDEX_NAMES: tuple[str, ...] = (
    "ux_side_effect_once",
    "ux_one_active_lease",
    "ix_lease_token",
    "ix_events_type",
    "ix_events_task",
    "ix_events_corr",
)

VIEW_NAMES: tuple[str, ...] = (
    "decision_ledger",
    "experiment_ledger",
    "incident_ledger",
    "cost_ledger",
)

TRIGGER_NAMES: tuple[str, ...] = (
    "trg_events_no_update",
    "trg_events_no_delete",
)

__all__ = [
    "SCHEMA_SQL",
    "TABLE_NAMES",
    "INDEX_NAMES",
    "VIEW_NAMES",
    "TRIGGER_NAMES",
]
