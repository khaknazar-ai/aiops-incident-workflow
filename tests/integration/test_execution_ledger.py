from pathlib import Path
from uuid import uuid4

import pytest

from agentops.domain import ApprovalRequest, RiskLevel
from agentops.persistence import (
    Database,
    ExecutionConflictError,
    ExecutionInProgressError,
    ExecutionLedgerRepository,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import (
    ActionExecutionOutput,
    Actor,
    IdempotencyConflict,
    Role,
    ServiceInput,
    ToolDefinition,
    ToolExecutionError,
    ToolGateway,
)


def test_execution_ledger_claim_replay_and_fingerprint_conflict(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'ledger.sqlite').as_posix()}")
    database.create_schema()

    with database.session() as session:
        repository = ExecutionLedgerRepository(session)
        claim = repository.claim(
            execution_key="scope:key-1",
            tool_name="demo",
            parameter_hash="a" * 64,
        )
        assert claim.replayed is False
        assert claim.row.attempt_count == 1
        repository.complete(claim.row.id, {"value": "done"})

    with database.session() as session:
        repository = ExecutionLedgerRepository(session)
        replay = repository.claim(
            execution_key="scope:key-1",
            tool_name="demo",
            parameter_hash="a" * 64,
        )
        assert replay.replayed is True
        assert replay.row.result_json == {"value": "done"}
        with pytest.raises(ExecutionConflictError):
            repository.claim(
                execution_key="scope:key-1",
                tool_name="demo",
                parameter_hash="b" * 64,
            )


def test_cached_failed_claim_cannot_overwrite_another_session_success(tmp_path):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'claim-race.sqlite').as_posix()}")
    database.create_schema()
    args = {"execution_key": "scope:race", "tool_name": "demo", "parameter_hash": "a" * 64}
    try:
        with database.session() as session:
            repo = ExecutionLedgerRepository(session)
            claim = repo.claim(**args)
            repo.fail(claim.row.id, error_code="SafeFailure", error_message="no effect")
        with database.session() as old_session:
            old_repo = ExecutionLedgerRepository(old_session)
            cached = old_repo.get(args["execution_key"])
            assert cached.status == "FAILED"
            with database.session() as current:
                repo = ExecutionLedgerRepository(current)
                claim = repo.claim(**args)
                repo.complete(claim.row.id, {"done": True})
            replay = old_repo.claim(**args)
            assert replay.replayed and replay.row.status == "SUCCEEDED"
        with database.session() as session:
            assert ExecutionLedgerRepository(session).get(args["execution_key"]).result_json == {
                "done": True
            }
    finally:
        database.engine.dispose()


def test_persistent_gateway_replays_completed_execution_across_instances(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'gateway-ledger.sqlite').as_posix()}")
    database.create_schema()
    calls: list[str] = []

    def handler(request: ServiceInput, key: str | None) -> dict[str, object]:
        calls.append(request.service)
        return {
            "service": request.service,
            "action": "demo",
            "changed": True,
            "message": "side effect completed",
            "idempotency_key": key,
        }

    definition = ToolDefinition(
        name="demo_side_effect",
        description="test side effect",
        input_model=ServiceInput,
        output_model=ActionExecutionOutput,
        risk_level=RiskLevel.R0,
        required_permission="incident:read",
        timeout_seconds=1.0,
        max_retries=0,
        side_effecting=True,
        handler=handler,
    )
    actor = Actor(actor_id="viewer-1", role=Role.VIEWER)
    first_gateway = ToolGateway(simulator=object(), database=database)
    first_gateway.register(definition)
    first = first_gateway.call(
        "demo_side_effect",
        {"service": "payment-service"},
        actor,
        idempotency_key="durable-key",
    )

    second_gateway = ToolGateway(simulator=object(), database=database)
    second_gateway.register(definition)
    second = second_gateway.call(
        "demo_side_effect",
        {"service": "payment-service"},
        actor,
        idempotency_key="durable-key",
    )

    assert first.payload.changed is True
    assert second.payload == first.payload
    assert second.replayed is True
    assert calls == ["payment-service"]
    with pytest.raises(IdempotencyConflict):
        second_gateway.call(
            "demo_side_effect",
            {"service": "other-service"},
            actor,
            idempotency_key="durable-key",
        )


def test_unknown_execution_is_not_retried_automatically(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'unknown.sqlite').as_posix()}")
    database.create_schema()
    calls: list[str] = []

    def malformed_handler(request: ServiceInput, key: str | None) -> dict[str, object]:
        calls.append(request.service)
        return {"service": request.service, "action": "demo", "idempotency_key": key}

    definition = ToolDefinition(
        name="unknown_side_effect",
        description="test malformed result after a possible effect",
        input_model=ServiceInput,
        output_model=ActionExecutionOutput,
        risk_level=RiskLevel.R0,
        required_permission="incident:read",
        timeout_seconds=1.0,
        max_retries=0,
        side_effecting=True,
        handler=malformed_handler,
    )
    actor = Actor(actor_id="viewer-1", role=Role.VIEWER)
    first_gateway = ToolGateway(simulator=object(), database=database)
    first_gateway.register(definition)

    with pytest.raises(ToolExecutionError, match="malformed output"):
        first_gateway.call(
            "unknown_side_effect",
            {"service": "payment-service"},
            actor,
            idempotency_key="unknown-key",
        )

    second_gateway = ToolGateway(simulator=object(), database=database)
    second_gateway.register(definition)
    with pytest.raises(ToolExecutionError, match="unknown"):
        second_gateway.call(
            "unknown_side_effect",
            {"service": "payment-service"},
            actor,
            idempotency_key="unknown-key",
        )

    assert calls == ["payment-service"]


def test_unknown_execution_reconciles_only_with_valid_backend_receipt(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'reconcile.sqlite').as_posix()}")
    database.create_schema()
    calls: list[str] = []

    def malformed_handler(request: ServiceInput, key: str | None) -> dict[str, object]:
        calls.append(request.service)
        return {"service": request.service, "action": "demo", "idempotency_key": key}

    definition = ToolDefinition(
        name="reconcile_side_effect",
        description="test reconciliation",
        input_model=ServiceInput,
        output_model=ActionExecutionOutput,
        risk_level=RiskLevel.R0,
        required_permission="incident:read",
        timeout_seconds=1.0,
        max_retries=0,
        side_effecting=True,
        handler=malformed_handler,
    )
    actor = Actor(actor_id="viewer-1", role=Role.VIEWER)
    gateway = ToolGateway(simulator=object(), database=database)
    gateway.register(definition)

    with pytest.raises(ToolExecutionError, match="malformed output"):
        gateway.call(
            "reconcile_side_effect",
            {"service": "payment-service"},
            actor,
            idempotency_key="reconcile-key",
        )
    with pytest.raises(ToolExecutionError, match="valid backend receipt"):
        gateway.reconcile_unknown(
            "reconcile_side_effect",
            {"service": "payment-service"},
            actor,
            idempotency_key="reconcile-key",
            backend_receipt={"service": "payment-service", "action": "demo"},
        )

    with pytest.raises(ToolExecutionError, match="idempotency key"):
        gateway.reconcile_unknown(
            "reconcile_side_effect",
            {"service": "payment-service"},
            actor,
            idempotency_key="reconcile-key",
            backend_receipt={
                "service": "payment-service",
                "action": "demo",
                "changed": True,
                "message": "backend receipt confirmed",
                "idempotency_key": "other-key",
            },
        )

    reconciled = gateway.reconcile_unknown(
        "reconcile_side_effect",
        {"service": "payment-service"},
        actor,
        idempotency_key="reconcile-key",
        backend_receipt={
            "service": "payment-service",
            "action": "demo",
            "changed": True,
            "message": "backend receipt confirmed",
            "idempotency_key": "reconcile-key",
        },
    )
    replay = gateway.call(
        "reconcile_side_effect",
        {"service": "payment-service"},
        actor,
        idempotency_key="reconcile-key",
    )

    assert reconciled.replayed is True
    assert replay.replayed is True
    assert replay.payload.message == "backend receipt confirmed"
    assert calls == ["payment-service"]


def test_claimed_execution_blocks_a_second_database_session(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'in-progress.sqlite').as_posix()}")
    database.create_schema()

    with database.session() as session:
        claim = ExecutionLedgerRepository(session).claim(
            execution_key="scope:busy-key",
            tool_name="demo",
            parameter_hash="a" * 64,
        )
        assert claim.replayed is False

    with database.session() as session:
        with pytest.raises(ExecutionInProgressError):
            ExecutionLedgerRepository(session).claim(
                execution_key="scope:busy-key",
                tool_name="demo",
                parameter_hash="a" * 64,
            )


def test_backend_receipt_crash_is_reconciled_without_second_mutation(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'backend-receipt.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    arguments = {"service": "payment-service", "target_version": "v1.8.3"}
    approval = ApprovalRequest(
        action_id=uuid4(),
        run_id=uuid4(),
        tool_name="rollback_deployment",
        original_parameters=arguments,
    )
    approval.decide(approved=True, decided_by="approver-1")
    points: list[str] = []

    def crash(point: str) -> None:
        points.append(point)
        raise RuntimeError("backend receipt boundary crash")

    gateway = ToolGateway(simulator, database=database, fault_injector=crash)
    actor = Actor(actor_id="operator-1", role=Role.OPERATOR)
    with pytest.raises(ToolExecutionError, match="UNKNOWN"):
        gateway.call(
            "rollback_deployment",
            arguments,
            actor,
            approval=approval,
            idempotency_key="backend-receipt-key",
        )

    assert points == ["after_backend_receipt"]
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"
    receipt = simulator.get_mutation_receipt("backend-receipt-key")
    assert receipt is not None

    replay_gateway = ToolGateway(simulator, database=database)
    with pytest.raises(ToolExecutionError, match="unknown"):
        replay_gateway.call(
            "rollback_deployment",
            arguments,
            actor,
            approval=approval,
            idempotency_key="backend-receipt-key",
        )

    reconciled = replay_gateway.reconcile_unknown(
        "rollback_deployment",
        arguments,
        actor,
        idempotency_key="backend-receipt-key",
        backend_receipt=receipt,
    )
    replay = replay_gateway.call(
        "rollback_deployment",
        arguments,
        actor,
        approval=approval,
        idempotency_key="backend-receipt-key",
    )

    assert reconciled.replayed is True
    assert replay.replayed is True
    assert replay.payload.idempotency_key == "backend-receipt-key"
    assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
