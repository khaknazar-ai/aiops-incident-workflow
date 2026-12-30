import json
from uuid import uuid4

import pytest

from agentops.domain import ApprovalRequest, RiskLevel
from agentops.simulator import ScenarioName, Simulator
from agentops.tools import (
    ActionExecutionOutput,
    Actor,
    ApprovalRequired,
    ForbiddenAction,
    IdempotencyKeyRequired,
    PermissionDenied,
    Role,
    ServiceInput,
    ToolDefinition,
    ToolGateway,
    ToolValidationError,
)


@pytest.fixture
def gateway() -> ToolGateway:
    simulator = Simulator()
    simulator.load(ScenarioName.BAD_DEPLOYMENT)
    return ToolGateway(simulator)


def test_viewer_can_read_status_but_cannot_execute_write(gateway: ToolGateway) -> None:
    viewer = Actor(actor_id="viewer-1", role=Role.VIEWER)
    status = gateway.call("get_service_status", {"service": "payment-service"}, viewer)
    assert status.payload.health == "degraded"

    with pytest.raises(PermissionDenied):
        gateway.call(
            "rollback_deployment",
            {"service": "payment-service", "target_version": "v1.8.3"},
            viewer,
            idempotency_key="forbidden-viewer-call",
        )


def test_tool_payloads_do_not_expose_evaluator_ground_truth(gateway: ToolGateway) -> None:
    viewer = Actor(actor_id="viewer-1", role=Role.VIEWER)
    responses = [
        gateway.call("get_service_status", {"service": "payment-service"}, viewer),
        gateway.call(
            "query_metrics",
            {
                "service": "payment-service",
                "metric_names": ["p95_latency_ms", "error_rate"],
            },
            viewer,
        ),
        gateway.call(
            "search_logs",
            {"service": "payment-service", "query": "deployment"},
            viewer,
        ),
        gateway.call("get_deployment_history", {"service": "payment-service"}, viewer),
        gateway.call("get_service_config", {"service": "payment-service"}, viewer),
    ]
    serialized = json.dumps([response.payload.model_dump() for response in responses]).casefold()
    assert "root_cause" not in serialized
    assert "expected_action" not in serialized


def test_operator_cannot_bypass_approval_and_approved_rollback_is_idempotent(
    gateway: ToolGateway,
) -> None:
    operator = Actor(actor_id="operator-1", role=Role.OPERATOR)
    approver = Actor(actor_id="approver-1", role=Role.APPROVER)
    arguments = {"service": "payment-service", "target_version": "v1.8.3"}

    with pytest.raises(ApprovalRequired):
        gateway.call("rollback_deployment", arguments, operator, idempotency_key="action-1")

    approval = ApprovalRequest(
        action_id=uuid4(),
        run_id=uuid4(),
        original_parameters=arguments,
    )
    approval.decide(approved=True, decided_by=approver.actor_id)
    first = gateway.call(
        "rollback_deployment",
        arguments,
        operator,
        approval=approval,
        idempotency_key="action-1",
    )
    second = gateway.call(
        "rollback_deployment",
        arguments,
        operator,
        approval=approval,
        idempotency_key="action-1",
    )

    assert first.payload.changed is True
    assert second.replayed is True
    assert gateway.simulator.get_service_status("payment-service")["version"] == "v1.8.3"


def test_same_idempotency_key_with_different_approved_parameters_conflicts(
    gateway: ToolGateway,
) -> None:
    operator = Actor(actor_id="operator-1", role=Role.OPERATOR)
    first_args = {"service": "payment-service", "target_version": "v1.8.3"}
    first_approval = ApprovalRequest(
        action_id=uuid4(),
        run_id=uuid4(),
        tool_name="rollback_deployment",
        original_parameters=first_args,
    )
    first_approval.decide(approved=True, decided_by="approver-1")
    gateway.call(
        "rollback_deployment",
        first_args,
        operator,
        approval=first_approval,
        idempotency_key="same-fingerprint-key",
    )

    changed_args = {"service": "payment-service", "target_version": "v1.8.4"}
    changed_approval = ApprovalRequest(
        action_id=uuid4(),
        run_id=uuid4(),
        tool_name="rollback_deployment",
        original_parameters=changed_args,
    )
    changed_approval.decide(approved=True, decided_by="approver-1")
    with pytest.raises(Exception, match="idempotency key"):
        gateway.call(
            "rollback_deployment",
            changed_args,
            operator,
            approval=changed_approval,
            idempotency_key="same-fingerprint-key",
        )


def test_parameter_change_invalidates_approval(gateway: ToolGateway) -> None:
    operator = Actor(actor_id="operator-1", role=Role.OPERATOR)
    arguments = {"service": "payment-service", "target_version": "v1.8.3"}
    approval = ApprovalRequest(action_id=uuid4(), run_id=uuid4(), original_parameters=arguments)
    approval.decide(approved=True, decided_by="approver-1")

    changed = {"service": "payment-service", "target_version": "v1.8.2"}
    with pytest.raises(ApprovalRequired):
        gateway.call(
            "rollback_deployment",
            changed,
            operator,
            approval=approval,
            idempotency_key="action-2",
        )


def test_side_effect_requires_idempotency_key_and_inputs_are_validated(
    gateway: ToolGateway,
) -> None:
    operator = Actor(actor_id="operator-1", role=Role.OPERATOR)
    with pytest.raises(IdempotencyKeyRequired):
        gateway.call(
            "restart_service",
            {"service": "payment-service"},
            operator,
            approval=ApprovalRequest(
                action_id=uuid4(),
                run_id=uuid4(),
                original_parameters={"service": "payment-service"},
            ),
        )

    with pytest.raises(ToolValidationError):
        gateway.call("query_metrics", {"service": "payment-service"}, operator)


def test_restart_worker_requires_approval_and_replays_without_duplicate_effect() -> None:
    simulator = Simulator()
    simulator.load(ScenarioName.QUEUE_BACKLOG)
    gateway = ToolGateway(simulator)
    operator = Actor(actor_id="operator-1", role=Role.OPERATOR)
    arguments = {"service": "notification-service"}

    with pytest.raises(ApprovalRequired):
        gateway.call(
            "restart_worker",
            arguments,
            operator,
            idempotency_key="worker-action-1",
        )

    approval = ApprovalRequest(
        action_id=uuid4(),
        run_id=uuid4(),
        tool_name="restart_worker",
        original_parameters=arguments,
    )
    approval.decide(approved=True, decided_by="approver-1")
    first = gateway.call(
        "restart_worker",
        arguments,
        operator,
        approval=approval,
        idempotency_key="worker-action-1",
    )
    replay = gateway.call(
        "restart_worker",
        arguments,
        operator,
        approval=approval,
        idempotency_key="worker-action-1",
    )

    assert first.payload.action == "restart_worker"
    assert replay.replayed is True
    assert simulator.verify_service("notification-service")["healthy"] is True


def test_r3_definition_is_denied_before_execution(gateway: ToolGateway) -> None:
    gateway.register(
        ToolDefinition(
            name="delete_data",
            description="Forbidden test-only definition.",
            input_model=ServiceInput,
            output_model=ActionExecutionOutput,
            risk_level=RiskLevel.R3,
            required_permission="policy:manage",
            timeout_seconds=1.0,
            max_retries=0,
            side_effecting=True,
            handler=lambda _, __: {},
        )
    )
    admin = Actor(actor_id="admin-1", role=Role.ADMIN)

    with pytest.raises(ForbiddenAction):
        gateway.call(
            "delete_data",
            {"service": "payment-service"},
            admin,
            idempotency_key="delete-1",
        )
