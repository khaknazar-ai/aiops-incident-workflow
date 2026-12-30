from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentops.checkpoint import CheckpointCompatibilityError
from agentops.domain import AgentRun, Incident, Severity
from agentops.persistence import (
    AgentRunRepository,
    Database,
    IncidentRepository,
    PersistenceError,
    RunBudgetRepository,
)
from agentops.simulator import PersistentSimulator, ScenarioName, Simulator
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage.graph import IncidentTriageRuntime


def _runtime(
    tmp_path: Path,
    simulator: Simulator,
    database: Database,
    **kwargs: object,
) -> IncidentTriageRuntime:
    return IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        **kwargs,
    )


def test_run_budget_snapshot_survives_runtime_recreation(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = _runtime(tmp_path, simulator, database, max_steps=24)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        runtime.close()

    with database.session() as session:
        budget = RunBudgetRepository(session).require(pending.run.id)
        assert (budget.max_steps, budget.max_llm_calls, budget.max_tool_calls) == (24, 16, 20)
        assert budget.steps_used == pending.state["step_count"]
        assert budget.llm_calls_used == pending.state["llm_call_count"]
        assert budget.tool_calls_used == pending.state["tool_call_count"]
        assert budget.active_started_at is None
        elapsed_before = budget.active_elapsed_seconds

    runtime2 = _runtime(tmp_path, simulator, database, max_steps=24)
    try:
        resumed = runtime2.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
    finally:
        runtime2.close()

    with database.session() as session:
        budget = RunBudgetRepository(session).require(pending.run.id)
        assert budget.steps_used == resumed.state["step_count"]
        assert budget.llm_calls_used == resumed.state["llm_call_count"]
        assert budget.tool_calls_used == resumed.state["tool_call_count"]
        assert budget.active_started_at is None
        assert budget.active_elapsed_seconds >= elapsed_before


def test_recovery_charges_uncertain_active_segment_before_graph_resume(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = _runtime(tmp_path, simulator, database)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        runtime.close()

    started_at = datetime.now(UTC) - timedelta(seconds=120)
    with database.session() as session:
        budget = RunBudgetRepository(session).require(pending.run.id)
        budget.active_started_at = started_at

    runtime2 = _runtime(tmp_path, simulator, database)
    try:
        resumed = runtime2.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
    finally:
        runtime2.close()

    assert resumed.run.status.value == "BLOCKED"
    assert resumed.state["final_outcome"] == "budget_exceeded"
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"
    with database.session() as session:
        budget = RunBudgetRepository(session).require(pending.run.id)
        assert budget.active_started_at is None
        assert budget.active_elapsed_seconds >= 120


def test_budget_limit_change_is_rejected_before_approval_decision(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    simulator = Simulator()
    runtime = _runtime(tmp_path, simulator, database)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        runtime.close()

    runtime2 = _runtime(tmp_path, simulator, database, max_steps=27)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="budget limits"):
            runtime2.resume_approval(
                actor=Actor(actor_id="approver-1", role=Role.APPROVER),
                approved=True,
                run_id=pending.run.id,
            )
    finally:
        runtime2.close()

    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"


def test_durable_llm_reservation_is_monotonic_against_stale_snapshot() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    incident = Incident(
        title="budget reservation",
        description="reservation contract",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(incident_id=incident.id)
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        repository = RunBudgetRepository(session)
        repository.ensure(
            run_id=run.id,
            max_steps=10,
            max_llm_calls=2,
            max_tool_calls=10,
            max_active_seconds=60,
        )
        assert repository.reserve_llm_attempt(run.id) == 1
        repository.update_snapshot(
            run.id,
            steps_used=0,
            llm_calls_used=0,
            tool_calls_used=0,
            active_elapsed_seconds=0,
            active_started_at=None,
        )
        assert repository.require(run.id).llm_calls_used == 1
        assert repository.reserve_llm_attempt(run.id) == 2
        with pytest.raises(PersistenceError, match="budget exhausted"):
            repository.reserve_llm_attempt(run.id)


def test_tool_reservation_keeps_verification_room_and_rejects_stale_usage(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'budget.sqlite').as_posix()}")
    simulator = Simulator()
    runtime = _runtime(tmp_path, simulator, database, max_tool_calls=7)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        with database.session() as session:
            repository = RunBudgetRepository(session)
            assert repository.require(pending.run.id).tool_calls_used == 4
            assert repository.reserve_tool_attempt(pending.run.id, required_remaining=3) == 5
            with pytest.raises(PersistenceError, match="tool attempt budget exhausted"):
                repository.reserve_tool_attempt(pending.run.id, required_remaining=3)
            assert repository.require(pending.run.id).tool_calls_used == 5
            repository.update_snapshot(
                pending.run.id,
                steps_used=0,
                llm_calls_used=0,
                tool_calls_used=0,
                active_elapsed_seconds=0,
                active_started_at=None,
            )
        # A new session must enforce the committed count, even with a stale caller.
        with database.session() as session:
            repository = RunBudgetRepository(session)
            assert repository.reserve_tool_attempt(pending.run.id, required_remaining=2) == 6
            assert repository.reserve_tool_attempt(pending.run.id) == 7
            with pytest.raises(PersistenceError, match="tool attempt budget exhausted"):
                repository.reserve_tool_attempt(pending.run.id)
    finally:
        runtime.close()
        database.engine.dispose()
