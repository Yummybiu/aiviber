"""Unit tests for the deterministic fault grading L0-L3 rule table (spec task 4.4).

Covers, against the design.md decision-5 table and Requirement 12:

* every :class:`FaultType` maps to exactly one :class:`FaultSeverity`
  (totality + determinism, R4.3 / R12);
* transient faults are L0 on a single occurrence and L1 when recurring
  (R12.1 / R12.2);
* the four representative L2 / L3 scenarios from R12.3 / R12.4 grade correctly;
* severity -> disposition is the fixed design-5 mapping; only L3 escalates and
  only L2 degrades;
* recording a disposition appends one ``INCIDENT_CREATED`` event that projects
  into the read-only ``incident_ledger`` view, for **every** severity incl. L0
  (R12.5 / Req 33), carrying severity + cause + disposition.
"""

from __future__ import annotations

import sqlite3

import pytest

from dual_ai_orchestrator.common.models import EventType, FaultSeverity
from dual_ai_orchestrator.control_plane import RuntimeGovernor
from dual_ai_orchestrator.control_plane.fault_classifier import (
    FAULT_SEVERITY_RULES,
    TRANSIENT_FAULT_TYPES,
    FaultDisposition,
    FaultRecorder,
    FaultSignal,
    FaultType,
    classify,
    classify_fault,
)
from dual_ai_orchestrator.persistence import EventStore, init_db


# --- determinism & totality --------------------------------------------------
def test_every_fault_type_maps_to_a_severity() -> None:
    for ft in FaultType:
        severity = classify_fault(FaultSignal(fault_type=ft))
        assert isinstance(severity, FaultSeverity)


def test_classification_is_deterministic() -> None:
    signal = FaultSignal(fault_type=FaultType.BALANCE_EXHAUSTED)
    first = classify_fault(signal)
    for _ in range(5):
        assert classify_fault(signal) is first


def test_non_transient_rule_table_is_exhaustive() -> None:
    non_transient = set(FaultType) - set(TRANSIENT_FAULT_TYPES)
    assert set(FAULT_SEVERITY_RULES) == non_transient


# --- transient: L0 single / L1 recurring (R12.1 / R12.2) ---------------------
@pytest.mark.parametrize("ft", sorted(TRANSIENT_FAULT_TYPES, key=lambda f: f.value))
def test_transient_single_occurrence_is_l0(ft: FaultType) -> None:
    assert classify_fault(FaultSignal(fault_type=ft, occurrence_count=1)) is FaultSeverity.L0


@pytest.mark.parametrize("ft", sorted(TRANSIENT_FAULT_TYPES, key=lambda f: f.value))
def test_transient_recurring_is_l1(ft: FaultType) -> None:
    assert classify_fault(FaultSignal(fault_type=ft, occurrence_count=2)) is FaultSeverity.L1


def test_occurrence_count_must_be_positive() -> None:
    with pytest.raises(ValueError):
        FaultSignal(fault_type=FaultType.TIMEOUT, occurrence_count=0)


# --- representative L2 / L3 scenarios (R12.3 / R12.4) ------------------------
@pytest.mark.parametrize(
    "ft",
    [
        FaultType.MODEL_FALLBACK,
        FaultType.BUDGET_THRESHOLD_DEGRADED,
        FaultType.GPU_INSUFFICIENT,
        FaultType.ONLINE_SEARCH_FAILURE,
    ],
)
def test_l2_scenarios(ft: FaultType) -> None:
    assert classify_fault(FaultSignal(fault_type=ft)) is FaultSeverity.L2


@pytest.mark.parametrize(
    "ft",
    [
        FaultType.BALANCE_EXHAUSTED,
        FaultType.AUTH_FAILURE,
        FaultType.ALL_BACKUPS_UNAVAILABLE,
        FaultType.DISK_FULL,
        FaultType.CRITICAL_DATA_LOSS,
        FaultType.NONCONVERGENCE,
        FaultType.IRREVERSIBLE_OPERATION_PENDING,
        FaultType.RESULT_CONTAMINATION,
        FaultType.NEEDS_RESOURCE_PROVISION,
        FaultType.BUDGET_HARD_STOP,
    ],
)
def test_l3_scenarios(ft: FaultType) -> None:
    assert classify_fault(FaultSignal(fault_type=ft)) is FaultSeverity.L3


def test_l1_endpoint_and_provider_scenarios() -> None:
    assert classify_fault(FaultSignal(fault_type=FaultType.NETWORK_ERROR)) is FaultSeverity.L1
    assert classify_fault(FaultSignal(fault_type=FaultType.ENDPOINT_FAILOVER)) is FaultSeverity.L1
    assert (
        classify_fault(FaultSignal(fault_type=FaultType.PROVIDER_UNAVAILABLE)) is FaultSeverity.L1
    )


# --- severity -> disposition mapping -----------------------------------------
def test_disposition_mapping_and_flags() -> None:
    cases = {
        FaultType.TIMEOUT: (FaultSeverity.L0, FaultDisposition.AUTO_ABSORB_LOG_ONLY, False, False),
        FaultType.NETWORK_ERROR: (
            FaultSeverity.L1,
            FaultDisposition.AUTO_RECOVER_WITH_RECORD,
            False,
            False,
        ),
        FaultType.GPU_INSUFFICIENT: (
            FaultSeverity.L2,
            FaultDisposition.DEGRADE_AND_NOTIFY,
            False,
            True,
        ),
        FaultType.BALANCE_EXHAUSTED: (
            FaultSeverity.L3,
            FaultDisposition.PAUSE_AND_ESCALATE,
            True,
            False,
        ),
    }
    for ft, (sev, disp, escalate, degrade) in cases.items():
        c = classify(FaultSignal(fault_type=ft))
        assert c.severity is sev
        assert c.disposition is disp
        assert c.requires_escalation is escalate
        assert c.requires_degraded is degrade


def test_only_l3_escalates_and_only_l2_degrades() -> None:
    for ft in FaultType:
        c = classify(FaultSignal(fault_type=ft, occurrence_count=2))
        assert c.requires_escalation is (c.severity is FaultSeverity.L3)
        assert c.requires_degraded is (c.severity is FaultSeverity.L2)


def test_cause_defaults_to_fault_type_value() -> None:
    assert classify(FaultSignal(fault_type=FaultType.DISK_FULL)).cause == "DISK_FULL"
    assert (
        classify(FaultSignal(fault_type=FaultType.DISK_FULL, cause="no space on /data")).cause
        == "no space on /data"
    )


# --- governor delegates to the same rule table -------------------------------
def test_governor_classify_fault_delegates() -> None:
    gov = RuntimeGovernor()
    assert gov.classify_fault(FaultSignal(fault_type=FaultType.RATE_LIMIT)) is FaultSeverity.L0
    assert (
        gov.classify_fault(FaultSignal(fault_type=FaultType.RATE_LIMIT, occurrence_count=5))
        is FaultSeverity.L1
    )
    assert (
        gov.classify_fault(FaultSignal(fault_type=FaultType.AUTH_FAILURE)) is FaultSeverity.L3
    )


# --- disposition recording -> Incident_Ledger (R12.5 / Req 33) ---------------
@pytest.fixture
def db(tmp_path) -> sqlite3.Connection:
    conn = init_db(tmp_path / "orchestrator.db")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def recorder(db: sqlite3.Connection) -> FaultRecorder:
    return FaultRecorder(EventStore(db))


def _incident_ledger_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM incident_ledger").fetchall()


def test_record_appends_incident_created_event(
    recorder: FaultRecorder, db: sqlite3.Connection
) -> None:
    classification, event = recorder.record(
        FaultSignal(fault_type=FaultType.BALANCE_EXHAUSTED, cause="credits hit 0"),
        project_id="p1",
        task_id="t1",
        correlation_id="corr-1",
    )
    assert event.event_type is EventType.INCIDENT_CREATED
    assert event.actor_type == "control_plane"
    assert event.payload_json["severity"] == "L3"
    assert event.payload_json["disposition"] == FaultDisposition.PAUSE_AND_ESCALATE.value
    assert event.payload_json["cause"] == "credits hit 0"
    assert classification.severity is FaultSeverity.L3

    # Projects into the read-only incident_ledger view.
    rows = _incident_ledger_rows(db)
    assert len(rows) == 1
    assert rows[0]["task_id"] == "t1"


def test_l0_disposition_is_still_recorded(
    recorder: FaultRecorder, db: sqlite3.Connection
) -> None:
    # R12.5 / Property 13: every disposition is recorded, including L0.
    classification, event = recorder.record(
        FaultSignal(fault_type=FaultType.TIMEOUT),
        project_id="p1",
        task_id="t1",
        correlation_id="corr-1",
    )
    assert classification.severity is FaultSeverity.L0
    assert event.payload_json["disposition"] == FaultDisposition.AUTO_ABSORB_LOG_ONLY.value
    assert len(_incident_ledger_rows(db)) == 1


def test_detail_is_persisted_in_payload(recorder: FaultRecorder) -> None:
    _, event = recorder.record(
        FaultSignal(fault_type=FaultType.GPU_INSUFFICIENT, detail={"required_gb": 40}),
        project_id="p1",
        task_id="t2",
        correlation_id="corr-2",
    )
    assert event.payload_json["detail"] == {"required_gb": 40}
