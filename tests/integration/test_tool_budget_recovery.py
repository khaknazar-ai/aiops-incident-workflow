"""Tool attempts must survive process loss before the node checkpoint commits."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from test_process_recovery import _run_worker
from test_recovery_boundaries import seed_command

from agentops.persistence import (
    AgentRunRepository,
    IncidentRepository,
    RunBudgetRepository,
    SimulationReceiptRow,
)
from agentops.tools import ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime


@pytest.mark.parametrize(
    "phase,exit_code,used_at_crash,used_after_recovery",
    [
        ("read-budget-crash", 76, 1, 8),
        ("action-budget-crash", 77, 5, 8),
        ("verification-budget-crash", 78, 7, 9),
    ],
)
def test_tool_reservation_survives_process_loss(
    tmp_path, phase, exit_code, used_at_crash, used_after_recovery
):
    database, simulator, run, _, _, _ = seed_command(tmp_path)
    now = datetime.now(UTC)
    kwargs = dict(
        database_url=str(database.engine.url),
        environment_id=run.environment_id,
        checkpoint_path=tmp_path / "checkpoint.sqlite",
        run_id=run.id,
        lease_ttl_seconds=30,
    )
    try:
        if phase != "read-budget-crash":
            pending = _run_worker(tmp_path, phase="start", lease_now=now, **kwargs)
            assert pending.returncode == 0, pending.stderr
            assert json.loads(pending.stdout)["status"] == "WAITING_FOR_APPROVAL"
        crashed = _run_worker(tmp_path, phase=phase, lease_now=now, **kwargs)
        assert crashed.returncode == exit_code, crashed.stderr
        with database.session() as session:
            assert RunBudgetRepository(session).require(run.id).tool_calls_used == used_at_crash
            assert IncidentRepository(session).require(run.incident_id).status.value != "OPEN"

        recovered_now = now + timedelta(seconds=31)
        if phase == "read-budget-crash":
            recovered = _run_worker(tmp_path, phase="start", lease_now=recovered_now, **kwargs)
            assert recovered.returncode == 0, recovered.stderr
            assert json.loads(recovered.stdout)["status"] == "WAITING_FOR_APPROVAL"
            with database.session() as session:
                assert RunBudgetRepository(session).require(run.id).tool_calls_used == 5
        completed = _run_worker(tmp_path, phase="resume", lease_now=recovered_now, **kwargs)
        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout)["status"] == "SUCCEEDED", completed.stdout
        with database.session() as session:
            assert (
                RunBudgetRepository(session).require(run.id).tool_calls_used == used_after_recovery
            )
            assert (
                AgentRunRepository(session).require(run.id).tool_call_count == used_after_recovery
            )
            assert IncidentRepository(session).require(run.incident_id).status.value == "RESOLVED"
            assert session.query(SimulationReceiptRow).count() == 1
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        database.engine.dispose()


def test_exhausted_durable_tool_budget_blocks_replayed_read(tmp_path):
    database, simulator, run, _, _, _ = seed_command(tmp_path)
    now = datetime.now(UTC)
    kwargs = dict(
        database_url=str(database.engine.url),
        environment_id=run.environment_id,
        checkpoint_path=tmp_path / "checkpoint.sqlite",
        run_id=run.id,
        lease_ttl_seconds=30,
    )
    try:
        crashed = _run_worker(tmp_path, phase="read-budget-crash", lease_now=now, **kwargs)
        assert crashed.returncode == 76, crashed.stderr
        with database.session() as session:
            budget = RunBudgetRepository(session).require(run.id)
            # Model an already consumed durable allowance with a stale graph snapshot.
            budget.tool_calls_used = budget.max_tool_calls
        recovered = _run_worker(
            tmp_path, phase="start", lease_now=now + timedelta(seconds=31), **kwargs
        )
        assert recovered.returncode == 0, recovered.stderr
        outcome = json.loads(recovered.stdout)
        assert outcome["status"] == "BLOCKED"
        assert outcome["error_code"] == "ToolBudgetExceeded"
        with database.session() as session:
            budget = RunBudgetRepository(session).require(run.id)
            assert budget.tool_calls_used == budget.max_tool_calls == 20
            assert session.query(SimulationReceiptRow).count() == 0
        assert simulator.mutation_history() == ()
    finally:
        database.engine.dispose()


def test_cancellation_keeps_reserved_attempt_in_terminal_run(tmp_path):
    database, simulator, run, _, _, _ = seed_command(tmp_path)
    gateway = ToolGateway(simulator)
    call = gateway.call

    def cancel_after_read(tool_name, *args, **kwargs):
        result = call(tool_name, *args, **kwargs)
        with database.session() as session:
            durable = AgentRunRepository(session).require(run.id)
            durable.request_cancel()
            AgentRunRepository(session).save(durable)
        return result

    gateway.call = cancel_after_read
    runtime = IncidentTriageRuntime(
        simulator, gateway, database=database, checkpoint_path=tmp_path / "checkpoint.sqlite"
    )
    try:
        cancelled = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert cancelled.run.status.value == "CANCELLED"
        assert cancelled.state["tool_call_count"] == cancelled.run.tool_call_count == 1
        with database.session() as session:
            assert RunBudgetRepository(session).require(run.id).tool_calls_used == 1
            assert AgentRunRepository(session).require(run.id).tool_call_count == 1
            assert session.query(SimulationReceiptRow).count() == 0
    finally:
        runtime.close()
        database.engine.dispose()
