from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateTable

from agentops.domain import (
    Action,
    AgentRun,
    ApprovalRequest,
    Incident,
    IncidentStatus,
    RiskLevel,
    Severity,
)
from agentops.persistence import (
    ActionRepository,
    ActionRow,
    AgentRunRepository,
    ApprovalRepository,
    Database,
    EntityNotFound,
    IncidentRepository,
    IncidentRow,
    StaleWriteError,
)


def test_sqlite_round_trip_preserves_domain_entities_and_hashes() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    incident = Incident(
        title="Payment latency regression",
        description="errors increased after a deployment",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="demo-user",
    )
    run = AgentRun(incident_id=incident.id)
    action = Action(
        run_id=run.id,
        action_type="rollback",
        tool_name="rollback_deployment",
        parameters={"service": "payment-service", "target_version": "v1.8.3"},
        risk_level=RiskLevel.R2,
    )
    approval = ApprovalRequest(
        action_id=action.id,
        run_id=run.id,
        original_parameters=action.parameters,
    )
    approval.decide(approved=True, decided_by="approver-1")

    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        ActionRepository(session).save(action)
        ApprovalRepository(session).save(approval)

    with database.session() as session:
        loaded_incident = IncidentRepository(session).require(incident.id)
        loaded_run = AgentRunRepository(session).require(run.id)
        loaded_action = ActionRepository(session).require(action.id)
        loaded_approval = ApprovalRepository(session).require(approval.id)

    assert loaded_incident.model_dump() == incident.model_dump()
    assert loaded_run.model_dump() == run.model_dump()
    assert loaded_action.parameter_hash == action.parameter_hash
    assert loaded_action.idempotency_key == action.idempotency_key
    assert loaded_approval.original_parameter_hash == approval.original_parameter_hash
    assert loaded_approval.permits(loaded_action.parameters)


def test_action_idempotency_key_is_unique() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    incident = Incident(
        title="Queue backlog",
        description="consumer stopped",
        service_name="notification-service",
        severity=Severity.SEV2,
        created_by="demo-user",
    )
    run = AgentRun(incident_id=incident.id)
    first = Action(
        run_id=run.id,
        action_type="restart",
        tool_name="restart_service",
        parameters={"service": "notification-service"},
        risk_level=RiskLevel.R1,
        idempotency_key="same-key",
    )
    second = Action(
        run_id=run.id,
        action_type="restart",
        tool_name="restart_service",
        parameters={"service": "notification-service"},
        risk_level=RiskLevel.R1,
        idempotency_key="same-key",
    )

    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        ActionRepository(session).save(first)
        with pytest.raises(IntegrityError):
            ActionRepository(session).save(second)
        session.rollback()


def test_missing_entity_is_explicit() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    with database.session() as session:
        try:
            IncidentRepository(session).require(uuid4())
        except EntityNotFound as exc:
            assert "incident not found" in str(exc)
        else:
            raise AssertionError("missing entity did not raise EntityNotFound")


def test_sqlite_foreign_keys_reject_orphan_agent_run() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    orphan = AgentRun(incident_id=uuid4())

    with database.session() as session:
        with pytest.raises(IntegrityError):
            AgentRunRepository(session).save(orphan)
        session.rollback()


def test_stale_incident_write_is_rejected_without_overwrite() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    incident = Incident(
        title="Stale write guard",
        description="two workers loaded the same incident",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="test",
    )

    with database.session() as session:
        IncidentRepository(session).save(incident)

    with database.session() as session:
        first = IncidentRepository(session).require(incident.id)
    with database.session() as session:
        second = IncidentRepository(session).require(incident.id)
        second.transition_to(IncidentStatus.INVESTIGATING)
        IncidentRepository(session).save(second)

    first.title = "stale overwrite attempt"
    with database.session() as session:
        with pytest.raises(StaleWriteError):
            IncidentRepository(session).save(first)

    with database.session() as session:
        current = IncidentRepository(session).require(incident.id)

    assert current.status is IncidentStatus.INVESTIGATING
    assert current.title == "Stale write guard"


def test_incident_save_maps_concurrent_update_to_stale_write(tmp_path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'concurrent.sqlite').as_posix()}")
    database.create_schema()
    incident = Incident(
        title="Concurrent write guard",
        description="two sessions update the same row",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="test",
    )

    with database.session() as session:
        IncidentRepository(session).save(incident)

    first_session = database.session_factory()
    try:
        first_row = first_session.get(IncidentRow, str(incident.id))
        assert first_row is not None
        first = first_row.to_domain()
        first_session.commit()

        with database.session() as session:
            second = IncidentRepository(session).require(incident.id)
            second.transition_to(IncidentStatus.INVESTIGATING)
            IncidentRepository(session).save(second)

        first.transition_to(IncidentStatus.INVESTIGATING)
        with pytest.raises(StaleWriteError):
            IncidentRepository(first_session).save(first)
        first_session.rollback()
    finally:
        first_session.close()
        database.engine.dispose()

    with database.session() as session:
        current = IncidentRepository(session).require(incident.id)

    assert current.version == 2
    assert current.status is IncidentStatus.INVESTIGATING


def test_requires_approval_constraint_is_postgresql_boolean_portable() -> None:
    compiled = str(CreateTable(ActionRow.__table__).compile(dialect=postgresql.dialect()))
    migration = Path("migrations/versions/0001_initial_schema.py").read_text(encoding="utf-8")

    assert "requires_approval IN (false, true)" in compiled
    assert "requires_approval IN (false, true)" in migration
    assert "requires_approval IN (0, 1)" not in migration
