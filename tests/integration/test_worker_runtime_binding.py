from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from agentops.approvals import ApprovalDecisionService
from agentops.domain import AgentRun, AgentRunStatus, Incident, Severity
from agentops.mcp import MCPClient
from agentops.llm import FakeLLMClient
from agentops.persistence import (
    AgentRunRepository,
    ApprovalRequestRow,
    Database,
    EnvironmentReservationRepository,
    IncidentRepository,
    OutboxRow,
)
from agentops.settings import LLMSettings
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import ToolGateway
from agentops.worker import (
    CommandWorker,
    DurableRuntimeFactory,
    RuntimeCommandError,
    RuntimeCommandExecutor,
)
from agentops.worker.dispatch import DispatchMessage
from agentops.workflows.incident_triage import IncidentTriageRuntime

NOW = datetime(2026, 9, 13, tzinfo=UTC)


def _seed_run(*, environment: bool) -> tuple[Database, AgentRun, PersistentSimulator | None]:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    simulator = (
        PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT) if environment else None
    )
    incident = Incident(
        title="queued incident",
        description="durable worker binding",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(
        incident_id=incident.id,
        environment_id=simulator.environment_identity.environment_id if simulator else None,
    )
    run.transition_to(AgentRunStatus.QUEUED)
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
    return database, run, simulator


def _message(run: AgentRun, *, environment_id: object = None) -> DispatchMessage:
    payload: dict[str, object] = {
        "run_id": str(run.id),
        "incident_id": str(run.incident_id),
        "configuration": {"scenario": ScenarioName.BAD_DEPLOYMENT.value},
    }
    selected_environment = environment_id if environment_id is not None else run.environment_id
    if selected_environment is not None:
        payload["environment_id"] = str(selected_environment)
    return DispatchMessage(
        event_id=uuid4(),
        event_key=f"run:{run.id}:created",
        event_type="run.created",
        aggregate_type="agent_run",
        aggregate_id=str(run.id),
        payload=payload,
        attempt=1,
    )


def test_durable_factory_runs_same_queued_run_and_resumes_approval(tmp_path: Path) -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    factory = DurableRuntimeFactory(database, checkpoint_path=checkpoint_path)
    created = _message(run)
    with database.session() as session:
        session.add(
            OutboxRow(
                id=str(created.event_id),
                event_key=created.event_key,
                event_type=created.event_type,
                aggregate_type=created.aggregate_type,
                aggregate_id=created.aggregate_id,
                payload_json=created.payload,
                created_at=NOW,
            )
        )

    worker = CommandWorker(
        RuntimeCommandExecutor(factory),
        database=database,
        owner_id="worker-start",
        clock=lambda: NOW,
    )
    started = worker.handle(created)

    assert started.processed is True
    with database.session() as session:
        persisted = AgentRunRepository(session).require(run.id)
        assert persisted.environment_id == simulator.environment_identity.environment_id
        assert persisted.status is AgentRunStatus.WAITING_FOR_APPROVAL
        pending = session.query(ApprovalRequestRow).filter_by(run_id=str(run.id)).one()
        approval_id = pending.id
        pending_action_id = pending.action_id

    committed = ApprovalDecisionService(database).decide(
        approval_id,
        actor_id="approver-1",
        actor_role="approver",
        approved=True,
        reason="verified rollback target",
    )
    assert committed.replayed is False
    with database.session() as session:
        approval_event = session.query(OutboxRow).filter_by(event_type="approval.decided").one()
        wakeup_event = session.query(OutboxRow).filter_by(event_type="run.approval_wakeup").one()
        assert wakeup_event.payload_json["wakeup_for_event_key"] == approval_event.event_key
        decision = DispatchMessage(
            event_id=UUID(wakeup_event.id),
            event_key=wakeup_event.event_key,
            event_type=wakeup_event.event_type,
            aggregate_type=wakeup_event.aggregate_type,
            aggregate_id=wakeup_event.aggregate_id,
            payload=wakeup_event.payload_json,
            attempt=1,
        )
        assert decision.payload["action_id"] == pending_action_id

    resumed = CommandWorker(
        RuntimeCommandExecutor(factory),
        database=database,
        owner_id="worker-resume",
        clock=lambda: NOW,
    ).handle(decision)

    assert resumed.processed is True
    with database.session() as session:
        persisted = AgentRunRepository(session).require(run.id)
        assert persisted.status is AgentRunStatus.SUCCEEDED
        assert session.get(OutboxRow, str(decision.event_id)).processed_at is not None
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"


def test_environment_factory_wires_only_status_read_to_local_mcp(monkeypatch) -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    monkeypatch.setenv("AGENTOPS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("AGENTOPS_LLM_PROTOCOL", "responses")
    monkeypatch.setenv("AGENTOPS_LLM_MODEL", "fake-deterministic")
    monkeypatch.setenv("AGENTOPS_MCP_READ_TOOL", "get_service_status")
    monkeypatch.setenv("UNRELATED_SECRET_FOR_TEST", "must-not-propagate")

    handler = DurableRuntimeFactory.from_environment(database)(_message(run))

    try:
        assert handler.runtime.gateway.routed_read_tools() == ("get_service_status",)
        assert isinstance(handler.runtime.gateway._read_transports["get_service_status"], MCPClient)
        assert "UNRELATED_SECRET_FOR_TEST" not in (
            handler.runtime.gateway._read_transports["get_service_status"].env or {}
        )
    finally:
        handler.runtime.close()
        database.engine.dispose()


def test_running_run_recovers_after_worker_loss_before_first_checkpoint(tmp_path: Path) -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    checkpoint_path = tmp_path / "start-recovery.sqlite"

    first = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database, execution_scope=f"run:{run.id}"),
        database=database,
        checkpoint_path=checkpoint_path,
        lease_owner_id="worker-before-loss",
    )
    persist_entities = first._persist_entities

    def crash_after_running_commit(*, check_lease: bool = True) -> None:
        persist_entities(check_lease=check_lease)
        if first._run is not None and first._run.status is AgentRunStatus.RUNNING:
            raise SystemExit("synthetic worker loss")

    first._persist_entities = crash_after_running_commit  # type: ignore[method-assign]
    with pytest.raises(SystemExit, match="worker loss"):
        first.run_existing(
            run_id=run.id,
            environment_id=simulator.environment_identity.environment_id,
            scenario=ScenarioName.BAD_DEPLOYMENT,
        )
    first.close()

    with database.session() as session:
        stranded = AgentRunRepository(session).require(run.id)
        assert stranded.status is AgentRunStatus.RUNNING
        reservation = EnvironmentReservationRepository(session).get_for_run(run.id)
        assert reservation is not None and reservation.released_at is None

    recovered_simulator = PersistentSimulator(
        database, simulator.environment_identity.environment_id
    )
    recovered = IncidentTriageRuntime(
        recovered_simulator,
        ToolGateway(
            recovered_simulator,
            database=database,
            execution_scope=f"run:{run.id}",
        ),
        database=database,
        checkpoint_path=checkpoint_path,
        lease_owner_id="worker-after-loss",
    )
    try:
        result = recovered.run_existing(
            run_id=run.id,
            environment_id=simulator.environment_identity.environment_id,
            scenario=ScenarioName.BAD_DEPLOYMENT,
        )
    finally:
        recovered.close()

    assert result.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
    assert recovered_simulator.get_service_status("payment-service")["version"] == "v1.8.4"


def test_running_run_resumes_from_latest_graph_checkpoint(tmp_path: Path) -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    checkpoint_path = tmp_path / "mid-graph-recovery.sqlite"

    def crash(**_: object) -> object:
        raise KeyboardInterrupt("synthetic process loss after graph checkpoint")

    # Same model identity as the recovering worker: only the process is lost.
    crashing = FakeLLMClient()
    crashing.generate_structured = crash  # type: ignore[method-assign]

    first = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database, execution_scope=f"run:{run.id}"),
        crashing,
        database=database,
        checkpoint_path=checkpoint_path,
        lease_owner_id="worker-before-checkpoint-loss",
    )
    with pytest.raises(KeyboardInterrupt, match="process loss"):
        first.run_existing(
            run_id=run.id,
            environment_id=simulator.environment_identity.environment_id,
            scenario=ScenarioName.BAD_DEPLOYMENT,
        )
    first.close()

    recovered_simulator = PersistentSimulator(
        database, simulator.environment_identity.environment_id
    )
    recovered = IncidentTriageRuntime(
        recovered_simulator,
        ToolGateway(
            recovered_simulator,
            database=database,
            execution_scope=f"run:{run.id}",
        ),
        database=database,
        checkpoint_path=checkpoint_path,
        lease_owner_id="worker-after-checkpoint-loss",
    )
    try:
        result = recovered.run_existing(
            run_id=run.id,
            environment_id=simulator.environment_identity.environment_id,
            scenario=ScenarioName.BAD_DEPLOYMENT,
        )
    finally:
        recovered.close()

    assert result.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
    assert result.state["step_count"] > 0
    assert recovered_simulator.get_service_status("payment-service")["version"] == "v1.8.4"


def test_durable_factory_rejects_unbound_run_before_graph_creation() -> None:
    database, run, _ = _seed_run(environment=False)
    factory = DurableRuntimeFactory(database)

    with pytest.raises(RuntimeCommandError, match="not bound to an environment"):
        factory(_message(run))


def test_durable_factory_rejects_environment_mismatch() -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    factory = DurableRuntimeFactory(database)

    with pytest.raises(RuntimeCommandError, match="does not match"):
        factory(_message(run, environment_id=uuid4()))


def test_cancel_handler_requires_committed_intent() -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    message = DispatchMessage(
        event_id=uuid4(),
        event_key=f"run:{run.id}:cancelled",
        event_type="run.cancel_requested",
        aggregate_type="agent_run",
        aggregate_id=str(run.id),
        payload={"run_id": str(run.id)},
        attempt=1,
    )

    with pytest.raises(RuntimeCommandError, match="committed cancellation intent"):
        DurableRuntimeFactory(database)(message).cancel(message)


def test_running_cancel_keeps_active_reservation_for_owner() -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    identity = simulator.environment_identity
    with database.session() as session:
        EnvironmentReservationRepository(session).acquire(
            identity.environment_id,
            run.id,
            generation=identity.generation,
            now=NOW,
        )
        persisted = AgentRunRepository(session).require(run.id)
        persisted.transition_to(AgentRunStatus.RUNNING)
        persisted.request_cancel(requested_at=NOW)
        AgentRunRepository(session).save(persisted)

    message = DispatchMessage(
        event_id=uuid4(),
        event_key=f"run:{run.id}:cancelled",
        event_type="run.cancel_requested",
        aggregate_type="agent_run",
        aggregate_id=str(run.id),
        payload={"run_id": str(run.id)},
        attempt=1,
    )
    result = DurableRuntimeFactory(database)(message).cancel(message)

    assert result.status is AgentRunStatus.RUNNING
    with database.session() as session:
        reservation = EnvironmentReservationRepository(session).require_for_environment(
            identity.environment_id
        )
        assert reservation.released_at is None
        persisted = AgentRunRepository(session).require(run.id)
        assert persisted.status is AgentRunStatus.RUNNING
        assert persisted.cancel_requested_at == NOW


def test_cancel_handler_releases_preexisting_reservation_idempotently() -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    identity = simulator.environment_identity
    with database.session() as session:
        EnvironmentReservationRepository(session).acquire(
            identity.environment_id,
            run.id,
            generation=identity.generation,
            now=NOW,
        )
        persisted = AgentRunRepository(session).require(run.id)
        persisted.transition_to(AgentRunStatus.CANCELLED)
        AgentRunRepository(session).save(persisted)

    message = DispatchMessage(
        event_id=uuid4(),
        event_key=f"run:{run.id}:cancelled",
        event_type="run.cancel_requested",
        aggregate_type="agent_run",
        aggregate_id=str(run.id),
        payload={
            "run_id": str(run.id),
            "environment_id": str(identity.environment_id),
        },
        attempt=1,
    )
    handler = DurableRuntimeFactory(database)(message)
    assert handler.cancel(message).status is AgentRunStatus.CANCELLED
    assert handler.cancel(message).status is AgentRunStatus.CANCELLED
    with database.session() as session:
        reservation = EnvironmentReservationRepository(session).require_for_environment(
            identity.environment_id
        )
        assert reservation.released_at is not None


def test_settings_bound_factory_passes_model_config_to_graph_runtime() -> None:
    database, run, simulator = _seed_run(environment=True)
    assert simulator is not None
    factory = DurableRuntimeFactory(
        database,
        llm_settings=LLMSettings(
            provider="fake",
            model="offline-s11c",
            max_retries=2,
            timeout_seconds=3.5,
        ),
    )

    handler = factory(_message(run))
    try:
        assert handler.runtime.model_config.model == "offline-s11c"
        assert handler.runtime.model_config.max_retries == 2
        assert handler.runtime.model_config.timeout_seconds == 3.5
    finally:
        handler.runtime.close()
