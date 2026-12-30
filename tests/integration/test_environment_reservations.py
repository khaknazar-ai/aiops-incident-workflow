from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from agentops.domain import AgentRun, Incident, Severity
from agentops.persistence import (
    AgentRunRepository,
    Database,
    EnvironmentReservationHeldError,
    EnvironmentReservationRepository,
    IncidentRepository,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage.graph import IncidentTriageRuntime


def _database_with_environment() -> tuple[Database, PersistentSimulator, str, str]:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    incident_one = Incident(
        title="reservation one",
        description="reservation test incident one",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    incident_two = Incident(
        title="reservation two",
        description="reservation test incident two",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run_one = AgentRun(incident_id=incident_one.id)
    run_two = AgentRun(incident_id=incident_two.id)
    with database.session() as session:
        incident_repository = IncidentRepository(session)
        run_repository = AgentRunRepository(session)
        incident_repository.save(incident_one)
        incident_repository.save(incident_two)
        run_repository.save(run_one)
        run_repository.save(run_two)
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    return database, simulator, str(run_one.id), str(run_two.id)


def test_environment_reservation_conflicts_until_explicit_release() -> None:
    database, simulator, run_one_id, run_two_id = _database_with_environment()
    identity = simulator.environment_identity
    now = datetime(2026, 9, 13, 0, 0, tzinfo=UTC)
    try:
        with database.session() as session:
            repository = EnvironmentReservationRepository(session)
            first = repository.acquire(
                identity.environment_id,
                run_one_id,
                generation=identity.generation,
                now=now,
            )
            assert first.run_id == run_one_id
            with pytest.raises(EnvironmentReservationHeldError):
                repository.acquire(
                    identity.environment_id,
                    run_two_id,
                    generation=identity.generation,
                    now=now + timedelta(seconds=1),
                )
            released = repository.release(
                identity.environment_id,
                run_one_id,
                generation=identity.generation,
                now=now + timedelta(seconds=2),
            )
            assert released.released_at == now + timedelta(seconds=2)
            second = repository.acquire(
                identity.environment_id,
                run_two_id,
                generation=identity.generation,
                now=now + timedelta(seconds=3),
            )
            assert second.run_id == run_two_id
            assert second.released_at is None
    finally:
        database.engine.dispose()


def test_runtime_keeps_reservation_during_approval_and_blocks_second_run(tmp_path) -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    environment_id = simulator.environment_identity.environment_id
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    try:
        runtime_one = IncidentTriageRuntime(
            simulator,
            ToolGateway(simulator, database=database),
            database=database,
            checkpoint_path=checkpoint_path,
            lease_owner_id="worker-one",
        )
        pending = runtime_one.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        runtime_two_simulator = PersistentSimulator(database, environment_id)
        runtime_two = IncidentTriageRuntime(
            runtime_two_simulator,
            ToolGateway(runtime_two_simulator, database=database),
            database=database,
            lease_owner_id="worker-two",
        )
        with pytest.raises(EnvironmentReservationHeldError):
            runtime_two.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        with database.session() as session:
            reservation = EnvironmentReservationRepository(session).require_for_environment(
                environment_id
            )
            assert reservation.run_id == str(pending.run.id)
            assert reservation.released_at is None
        resumed = runtime_one.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
        )
        assert resumed.run.status.value == "SUCCEEDED"
        with database.session() as session:
            reservation = EnvironmentReservationRepository(session).require_for_environment(
                environment_id
            )
            assert reservation.released_at is not None
    finally:
        database.engine.dispose()
