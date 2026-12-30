from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from agentops.domain import AgentRun, Incident, Severity
from agentops.persistence import (
    AgentRunRepository,
    Database,
    IncidentRepository,
    RunBudgetRepository,
    RunLeaseFencedError,
    RunLeaseHeldError,
    RunLeaseRepository,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage.graph import IncidentTriageRuntime


def _database_with_run() -> tuple[Database, str]:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    incident = Incident(
        title="lease test",
        description="lease test incident",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(incident_id=incident.id)
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
    return database, str(run.id)


def test_run_lease_acquire_renew_release_and_generation() -> None:
    database, run_id = _database_with_run()
    first_now = datetime(2026, 9, 13, 0, 0, tzinfo=UTC)
    try:
        with database.session() as session:
            repository = RunLeaseRepository(session)
            first = repository.acquire(
                run_id,
                owner_id="worker-a",
                now=first_now,
                ttl_seconds=10,
            )
            assert first.generation == 1
            with pytest.raises(RunLeaseHeldError):
                repository.acquire(
                    run_id,
                    owner_id="worker-b",
                    now=first_now + timedelta(seconds=5),
                    ttl_seconds=10,
                )

        with database.session() as session:
            repository = RunLeaseRepository(session)
            renewed = repository.renew(
                run_id,
                owner_id="worker-a",
                generation=1,
                now=first_now + timedelta(seconds=6),
                ttl_seconds=10,
            )
            assert renewed.generation == 1
            repository.release(
                run_id,
                owner_id="worker-a",
                generation=1,
                now=first_now + timedelta(seconds=7),
            )

        with database.session() as session:
            repository = RunLeaseRepository(session)
            second = repository.acquire(
                run_id,
                owner_id="worker-b",
                now=first_now + timedelta(seconds=8),
                ttl_seconds=10,
            )
            assert second.generation == 2
            with pytest.raises(RunLeaseFencedError):
                repository.assert_owner(
                    run_id,
                    owner_id="worker-a",
                    generation=1,
                    now=first_now + timedelta(seconds=8),
                )
    finally:
        database.engine.dispose()


def test_same_owner_can_refresh_an_expired_lease_before_takeover() -> None:
    database, run_id = _database_with_run()
    first_now = datetime(2026, 9, 13, 0, 0, tzinfo=UTC)
    try:
        with database.session() as session:
            repository = RunLeaseRepository(session)
            lease = repository.acquire(
                run_id,
                owner_id="worker-a",
                now=first_now,
                ttl_seconds=1,
            )
            renewed = repository.renew(
                run_id,
                owner_id="worker-a",
                generation=lease.generation,
                now=first_now + timedelta(seconds=2),
                ttl_seconds=1,
            )
            assert renewed.generation == lease.generation
            assert renewed.expires_at == first_now + timedelta(seconds=3)

        with database.session() as session:
            repository = RunLeaseRepository(session)
            takeover = repository.acquire(
                run_id,
                owner_id="worker-b",
                now=first_now + timedelta(seconds=4),
                ttl_seconds=10,
            )
            assert takeover.generation == 2
            with pytest.raises(RunLeaseFencedError):
                repository.renew(
                    run_id,
                    owner_id="worker-a",
                    generation=1,
                    now=first_now + timedelta(seconds=4),
                    ttl_seconds=1,
                )
    finally:
        database.engine.dispose()


def test_budget_snapshot_refreshes_expired_lease_in_write_transaction() -> None:
    database, run_id = _database_with_run()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    now = datetime(2026, 9, 13, 0, 0, tzinfo=UTC)

    def lease_clock() -> datetime:
        return now

    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        lease_owner_id="worker-a",
        lease_ttl_seconds=1,
        lease_clock=lease_clock,
    )
    try:
        with database.session() as session:
            runtime._run = AgentRunRepository(session).require(run_id)
        runtime._acquire_reservation()
        runtime._acquire_lease()

        # Expiry alone must not fence the same generation before another worker
        # takes over. The write transaction refreshes the lease before mutation.
        now += timedelta(seconds=2)
        runtime._persist_budget_snapshot({"step_count": 3, "tool_call_count": 2})

        with database.session() as session:
            lease = RunLeaseRepository(session).require(run_id)
            budget = RunBudgetRepository(session).require(run_id)
            assert lease.owner_id == "worker-a"
            assert lease.generation == 1
            assert lease.expires_at == now.replace(tzinfo=None) + timedelta(seconds=1)
            assert budget.steps_used == 3
            assert budget.tool_calls_used == 2
    finally:
        runtime._release_lease()
        runtime._release_reservation()
        database.engine.dispose()


def test_expired_worker_is_fenced_before_persistent_mutation() -> None:
    database, run_id = _database_with_run()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    first_now = datetime(2026, 9, 13, 0, 0, tzinfo=UTC)
    try:
        with database.session() as session:
            lease = RunLeaseRepository(session).acquire(
                run_id,
                owner_id="worker-a",
                now=first_now,
                ttl_seconds=1,
            )
            generation = lease.generation
            RunLeaseRepository(session).acquire(
                run_id,
                owner_id="worker-b",
                now=first_now + timedelta(seconds=2),
                ttl_seconds=30,
            )

        def guard() -> None:
            with database.session() as session:
                RunLeaseRepository(session).assert_owner(
                    run_id,
                    owner_id="worker-a",
                    generation=generation,
                    now=first_now + timedelta(seconds=3),
                )

        fenced = PersistentSimulator(
            database,
            simulator.environment_identity.environment_id,
            mutation_guard=guard,
        )
        with pytest.raises(RunLeaseFencedError):
            fenced.rollback_deployment(
                "payment-service",
                "v1.8.3",
                "stale-worker-effect",
            )
        assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"
        assert fenced.get_mutation_receipt("stale-worker-effect") is None
    finally:
        database.engine.dispose()


def test_receipt_replay_remains_safe_after_lease_changes() -> None:
    database, run_id = _database_with_run()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    first_now = datetime(2026, 9, 13, 0, 0, tzinfo=UTC)
    try:
        with database.session() as session:
            lease = RunLeaseRepository(session).acquire(
                run_id,
                owner_id="worker-a",
                now=first_now,
                ttl_seconds=10,
            )
            generation = lease.generation

        def guard() -> None:
            with database.session() as session:
                RunLeaseRepository(session).assert_owner(
                    run_id,
                    owner_id="worker-a",
                    generation=generation,
                    now=first_now,
                )

        guarded = PersistentSimulator(
            database,
            simulator.environment_identity.environment_id,
            mutation_guard=guard,
        )
        first = guarded.rollback_deployment(
            "payment-service",
            "v1.8.3",
            "replay-after-lease",
        )

        with database.session() as session:
            RunLeaseRepository(session).acquire(
                run_id,
                owner_id="worker-b",
                now=first_now + timedelta(seconds=11),
                ttl_seconds=30,
            )
        replay = guarded.rollback_deployment(
            "payment-service",
            "v1.8.3",
            "replay-after-lease",
        )
        assert replay == first
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        database.engine.dispose()


def test_runtime_releases_lease_at_approval_wait_and_terminal_resume(tmp_path) -> None:
    database, _ = _database_with_run()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    environment_id = simulator.environment_identity.environment_id
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    try:
        runtime1 = IncidentTriageRuntime(
            simulator,
            ToolGateway(simulator, database=database),
            database=database,
            checkpoint_path=checkpoint_path,
            lease_owner_id="worker-a",
        )
        pending = runtime1.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        assert pending.run.status.value == "WAITING_FOR_APPROVAL"
        with database.session() as session:
            released = RunLeaseRepository(session).require(pending.run.id)
            assert released.owner_id == "worker-a"
            assert released.expires_at <= datetime.now(UTC).replace(tzinfo=None)

        runtime2_simulator = PersistentSimulator(database, environment_id)
        runtime2 = IncidentTriageRuntime(
            runtime2_simulator,
            ToolGateway(runtime2_simulator, database=database),
            database=database,
            checkpoint_path=checkpoint_path,
            lease_owner_id="worker-b",
        )
        resumed = runtime2.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
        assert resumed.run.status.value == "SUCCEEDED"
        with database.session() as session:
            terminal = RunLeaseRepository(session).require(pending.run.id)
            assert terminal.owner_id == "worker-b"
            assert terminal.expires_at <= datetime.now(UTC).replace(tzinfo=None)
    finally:
        database.engine.dispose()


def test_runtime_bound_simulator_fences_stale_worker_after_takeover() -> None:
    database, run_id = _database_with_run()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    now = datetime(2026, 9, 13, 0, 0, tzinfo=UTC)

    def lease_clock() -> datetime:
        return now

    try:
        runtime = IncidentTriageRuntime(
            simulator,
            ToolGateway(simulator, database=database),
            database=database,
            lease_owner_id="worker-a",
            lease_ttl_seconds=1,
            lease_clock=lease_clock,
        )
        with database.session() as session:
            runtime._run = AgentRunRepository(session).require(run_id)
        runtime._acquire_reservation()
        runtime._acquire_lease()
        with database.session() as session:
            RunLeaseRepository(session).acquire(
                runtime._run.id,
                owner_id="worker-b",
                now=now + timedelta(seconds=2),
                ttl_seconds=30,
            )
        with pytest.raises(RunLeaseFencedError):
            runtime.simulator.rollback_deployment(
                "payment-service",
                "v1.8.3",
                "runtime-stale-worker",
            )
    finally:
        runtime._release_lease()
        database.engine.dispose()
