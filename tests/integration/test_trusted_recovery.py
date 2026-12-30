"""Trusted recovery must prove effect and ownership without invoking the backend."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import update

from agentops.approvals import ApprovalDecisionService
from agentops.persistence import (
    Database,
    ExecutionLedgerRepository,
    ExecutionRow,
    RunLeaseFencedError,
    RunLeaseRepository,
    SimulationReceiptRow,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolError, ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime


def setup_claim(tmp_path, *, effect):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=tmp_path / "checkpoint.sqlite",
    )
    runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    runtime._approval = (
        ApprovalDecisionService(database)
        .decide(
            runtime.current_approval.id, actor_id="approver", actor_role="approver", approved=True
        )
        .approval
    )
    runtime._acquire_lease()
    action = runtime.current_action
    with database.session() as session:
        ExecutionLedgerRepository(session).claim(
            execution_key=f"default:{action.idempotency_key}",
            tool_name=action.tool_name,
            parameter_hash=action.parameter_hash,
        )
    if effect:
        runtime.simulator.rollback_deployment("payment-service", "v1.8.3", action.idempotency_key)
    return database, runtime


def recover(runtime, generation=None):
    action = runtime.current_action
    runtime.gateway.recover_simulator_execution(
        action.tool_name,
        action.parameters,
        Actor(actor_id="operator", role=Role.OPERATOR),
        approval=runtime.current_approval,
        idempotency_key=action.idempotency_key,
        environment_generation=generation
        if generation is not None
        else runtime._reservation_generation,
        transaction_guard=runtime._assert_mutation_transaction,
    )


def test_missing_receipt_abstains_without_reexecution(tmp_path):
    database, runtime = setup_claim(tmp_path, effect=False)
    try:
        with pytest.raises(ToolError, match="no authoritative backend receipt"):
            recover(runtime)
        assert runtime.simulator.get_service_status("payment-service")["version"] == "v1.8.4"
        with database.session() as session:
            row = session.query(ExecutionRow).one()
            assert row.status == "CLAIMED" and row.attempt_count == 1
    finally:
        runtime._release_lease()
        runtime.close()
        database.engine.dispose()


@pytest.mark.parametrize(
    "binding", ["tool_name", "parameter_hash", "idempotency_key", "generation"]
)
def test_recovery_rejects_mismatched_receipt(tmp_path, binding):
    database, runtime = setup_claim(tmp_path, effect=True)
    try:
        if binding != "generation":
            with database.session() as session:
                values = (
                    {binding: "wrong"}
                    if binding != "idempotency_key"
                    else {
                        "result_json": {
                            **session.query(SimulationReceiptRow).one().result_json,
                            "idempotency_key": "wrong",
                        }
                    }
                )
                session.execute(update(SimulationReceiptRow).values(**values))
        with pytest.raises(ToolError):
            recover(runtime, generation=99 if binding == "generation" else None)
        with database.session() as session:
            assert session.query(ExecutionRow).one().status == "CLAIMED"
        assert (
            len(runtime.simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
        )
    finally:
        runtime._release_lease()
        runtime.close()
        database.engine.dispose()


def test_receipt_does_not_authorize_stale_owner(tmp_path):
    database, runtime = setup_claim(tmp_path, effect=True)
    try:
        with database.session() as session:
            RunLeaseRepository(session).acquire(
                runtime.current_action.run_id,
                owner_id="takeover",
                now=datetime.now(UTC) + timedelta(minutes=2),
                ttl_seconds=30,
            )
        with pytest.raises(RunLeaseFencedError):
            recover(runtime)
        with database.session() as session:
            assert session.query(ExecutionRow).one().status == "CLAIMED"
    finally:
        runtime._release_lease()
        runtime.close()
        database.engine.dispose()


def test_recovered_success_survives_late_failure_reports(tmp_path):
    database, runtime = setup_claim(tmp_path, effect=True)
    try:
        recover(runtime)
        recover(runtime)
        with database.session() as session:
            repo = ExecutionLedgerRepository(session)
            row = session.query(ExecutionRow).one()
            repo.fail(row.id, error_code="LateFailure", error_message="old worker")
            repo.mark_unknown(row.id, error_code="LateUnknown", error_message="old worker")
            assert row.status == "SUCCEEDED" and row.attempt_count == 1
    finally:
        runtime._release_lease()
        runtime.close()
        database.engine.dispose()
