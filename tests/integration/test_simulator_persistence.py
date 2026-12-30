from pathlib import Path
from threading import Event, Thread

import pytest
from sqlalchemy.orm import Session

from agentops.domain import AgentRun, AgentRunStatus, CancellationRequested, Incident, Severity
from agentops.persistence import (
    AgentRunRepository,
    Database,
    IncidentRepository,
    SimulationEnvironmentRepository,
)
from agentops.simulator import (
    EnvironmentIdentity,
    PersistentSimulator,
    ScenarioName,
    SimulationConflict,
    StaleEnvironmentError,
)


def test_persistent_simulator_reconstructs_state_and_receipt(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'simulator.sqlite').as_posix()}")
    database.create_schema()
    first = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)

    result = first.rollback_deployment("payment-service", "v1.8.3", "persist-key")
    identity = first.environment_identity

    with database.session() as session:
        row = SimulationEnvironmentRepository(session).require(identity.environment_id)
        assert "root_cause" not in row.state_json
        assert "expected_action" not in row.state_json

    second = PersistentSimulator(database, identity.environment_id)
    assert second.environment_identity == identity
    assert second.get_service_status("payment-service")["version"] == "v1.8.3"
    assert second.rollback_deployment("payment-service", "v1.8.3", "persist-key") == result
    assert second.environment_identity == identity
    second.restart_service("payment-service", "later-key")
    advanced_identity = second.environment_identity
    assert advanced_identity.version == identity.version + 1
    assert second.rollback_deployment("payment-service", "v1.8.3", "persist-key") == result
    assert second.environment_identity == advanced_identity


def test_persistent_reset_rotates_identity_and_old_environment_stays_reachable(
    tmp_path: Path,
) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'reset.sqlite').as_posix()}")
    database.create_schema()
    old = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    old.rollback_deployment("payment-service", "v1.8.3", "reset-key")
    old_identity = old.environment_identity

    new = old.reset()

    assert new.environment_identity.environment_id != old_identity.environment_id
    assert new.environment_identity.generation == old_identity.generation + 1
    assert new.get_service_status("payment-service")["version"] == "v1.8.4"
    assert new.rollback_deployment("payment-service", "v1.8.3", "reset-key")["changed"] is True
    assert (
        PersistentSimulator(database, old_identity.environment_id).get_service_status(
            "payment-service"
        )["version"]
        == "v1.8.3"
    )


def test_persistent_simulators_keep_scenarios_isolated(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'isolated.sqlite').as_posix()}")
    database.create_schema()
    deployment = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    outage = PersistentSimulator.create(database, ScenarioName.EXTERNAL_DEPENDENCY_OUTAGE)

    deployment.rollback_deployment("payment-service", "v1.8.3", "isolation-key")

    assert deployment.get_service_status("payment-service")["version"] == "v1.8.3"
    assert (
        outage.get_service_status("payment-service")["dependencies"]["fraud-api"] == "unavailable"
    )
    assert outage.verify_service("payment-service")["healthy"] is False


def test_persistent_receipt_rejects_same_key_with_different_fingerprint(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'conflict.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    simulator.rollback_deployment("payment-service", "v1.8.3", "conflict-key")

    with pytest.raises(SimulationConflict):
        simulator.rollback_deployment("payment-service", "v1.8.4", "conflict-key")


def test_transaction_guard_serializes_cancel_before_new_mutation(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'cancel-fence.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    incident = Incident(
        title="cancel fence",
        description="transaction-scoped cancel fence",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(
        incident_id=incident.id,
        environment_id=simulator.environment_identity.environment_id,
    )
    run.transition_to(AgentRunStatus.QUEUED)
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)

    def cancellation_guard(session: Session) -> None:
        durable = AgentRunRepository(session).require_for_update(run.id)
        if durable.cancel_requested_at is not None:
            raise CancellationRequested("cancel committed before simulator mutation")

    guarded = simulator.with_transaction_guard(cancellation_guard)
    before = simulator.environment_identity
    with database.session() as session:
        durable = AgentRunRepository(session).require_for_update(run.id)
        durable.request_cancel()
        AgentRunRepository(session).save(durable)

    with pytest.raises(CancellationRequested, match="cancel committed"):
        guarded.rollback_deployment("payment-service", "v1.8.3", "cancelled-effect")

    assert simulator.environment_identity == before
    assert guarded.get_mutation_receipt("cancelled-effect") is None


def test_cancel_commit_linearizes_around_locked_simulator_mutation(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'cancel-race.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    incident = Incident(
        title="cancel race",
        description="cancel and mutation have one ordering",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(
        incident_id=incident.id,
        environment_id=simulator.environment_identity.environment_id,
    )
    run.transition_to(AgentRunStatus.QUEUED)
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)

    guard_entered = Event()
    release_guard = Event()
    mutation_errors: list[BaseException] = []

    def cancellation_guard(session: Session) -> None:
        guard_entered.set()
        if not release_guard.wait(timeout=5):
            raise AssertionError("test guard was not released")
        durable = AgentRunRepository(session).require_for_update(run.id)
        if durable.cancel_requested_at is not None:
            raise CancellationRequested("cancel committed before simulator mutation")

    guarded = simulator.with_transaction_guard(cancellation_guard)

    def mutate() -> None:
        try:
            guarded.rollback_deployment("payment-service", "v1.8.3", "ordered-effect")
        except BaseException as exc:  # pragma: no cover - assertion below reports failures
            mutation_errors.append(exc)

    mutation_thread = Thread(target=mutate)
    mutation_thread.start()
    assert guard_entered.wait(timeout=5)

    cancel_done = Event()
    cancel_errors: list[BaseException] = []

    def cancel() -> None:
        try:
            with database.session() as session:
                durable = AgentRunRepository(session).require_for_update(run.id)
                durable.request_cancel()
                AgentRunRepository(session).save(durable)
            cancel_done.set()
        except BaseException as exc:  # pragma: no cover - assertion below reports failures
            cancel_errors.append(exc)

    cancel_thread = Thread(target=cancel)
    cancel_thread.start()
    release_guard.set()
    mutation_thread.join(timeout=5)
    cancel_thread.join(timeout=5)

    assert not mutation_errors
    assert not cancel_errors
    assert cancel_done.is_set()
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"
    with database.session() as session:
        assert AgentRunRepository(session).require(run.id).cancel_requested_at is not None


def test_transaction_guard_allows_receipt_replay_after_cancel(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'cancel-replay.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    incident = Incident(
        title="cancel replay",
        description="receipt remains replayable after cancellation",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(
        incident_id=incident.id,
        environment_id=simulator.environment_identity.environment_id,
    )
    run.transition_to(AgentRunStatus.QUEUED)
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)

    def cancellation_guard(session: Session) -> None:
        durable = AgentRunRepository(session).require_for_update(run.id)
        if durable.cancel_requested_at is not None:
            raise CancellationRequested("cancel committed before simulator mutation")

    guarded = simulator.with_transaction_guard(cancellation_guard)
    first = guarded.rollback_deployment("payment-service", "v1.8.3", "effect-before-cancel")
    with database.session() as session:
        durable = AgentRunRepository(session).require_for_update(run.id)
        durable.request_cancel()
        AgentRunRepository(session).save(durable)

    assert guarded.rollback_deployment("payment-service", "v1.8.3", "effect-before-cancel") == first
    with pytest.raises(CancellationRequested, match="cancel committed"):
        guarded.restart_service("payment-service", "new-effect-after-cancel")


def test_fenced_workers_reject_stale_environment_version_before_mutation(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'fence.sqlite').as_posix()}")
    database.create_schema()
    base = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    identity = base.environment_identity
    first = base.fenced()
    second = PersistentSimulator(
        database,
        identity.environment_id,
        expected_identity=EnvironmentIdentity(
            identity.environment_id, identity.generation, identity.version
        ),
    )

    first.rollback_deployment("payment-service", "v1.8.3", "fence-first")

    with pytest.raises(StaleEnvironmentError):
        second.rollback_deployment("payment-service", "v1.8.4", "fence-stale")

    assert base.environment_identity.version == identity.version + 1
    assert base.get_service_status("payment-service")["version"] == "v1.8.3"
