from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from agentops.domain import (
    Action,
    ActionStatus,
    AgentRun,
    AgentRunStatus,
    ApprovalRequest,
    Incident,
    IncidentStatus,
    InvalidTransition,
    InvariantViolation,
    RiskLevel,
    Severity,
)


def make_incident() -> Incident:
    return Incident(
        title="Payment latency regression",
        description="p95 and error rate increased after a deployment",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="demo-user",
    )


def test_incident_requires_verification_before_resolved() -> None:
    incident = make_incident()
    incident.transition_to(IncidentStatus.INVESTIGATING)
    incident.transition_to(IncidentStatus.MITIGATION_PROPOSED)
    incident.transition_to(IncidentStatus.MITIGATING)
    incident.transition_to(IncidentStatus.VERIFYING)

    with pytest.raises(InvariantViolation, match="successful verification"):
        incident.transition_to(IncidentStatus.RESOLVED)

    incident.transition_to(IncidentStatus.RESOLVED, verification_succeeded=True)
    assert incident.status is IncidentStatus.RESOLVED
    assert incident.resolved_at is not None


def test_invalid_incident_transition_is_rejected() -> None:
    with pytest.raises(InvalidTransition):
        make_incident().transition_to(IncidentStatus.RESOLVED)


def test_agent_run_lifecycle_is_bounded_by_explicit_transitions() -> None:
    run = AgentRun(incident_id=uuid4())
    run.transition_to(AgentRunStatus.QUEUED)
    run.transition_to(AgentRunStatus.RUNNING)
    run.transition_to(AgentRunStatus.SUCCEEDED)

    with pytest.raises(InvalidTransition):
        run.transition_to(AgentRunStatus.RUNNING)


def test_agent_run_cancellation_intent_is_idempotent_and_bounded() -> None:
    requested_at = datetime(2026, 9, 13, 12, 0, tzinfo=UTC)
    run = AgentRun(incident_id=uuid4())
    run.transition_to(AgentRunStatus.QUEUED)

    assert run.request_cancel(requested_at=requested_at) is True
    assert run.request_cancel(requested_at=requested_at + timedelta(minutes=1)) is False
    assert run.cancel_requested_at == requested_at
    assert run.status is AgentRunStatus.QUEUED

    run.transition_to(AgentRunStatus.CANCELLED)
    with pytest.raises(InvalidTransition, match="terminal run"):
        run.request_cancel()


def test_waiting_for_retry_can_transition_to_cancelled() -> None:
    run = AgentRun(incident_id=uuid4())
    run.transition_to(AgentRunStatus.QUEUED)
    run.transition_to(AgentRunStatus.RUNNING)
    run.transition_to(AgentRunStatus.WAITING_FOR_RETRY)
    run.request_cancel()
    run.transition_to(AgentRunStatus.CANCELLED)
    assert run.status is AgentRunStatus.CANCELLED


def test_action_parameter_hash_and_approval_binding() -> None:
    run_id = uuid4()
    action = Action(
        run_id=run_id,
        action_type="rollback",
        tool_name="rollback_deployment",
        parameters={"service": "payment-service", "target_version": "v1.8.3"},
        risk_level=RiskLevel.R2,
    )
    approval = ApprovalRequest(
        action_id=action.id,
        run_id=run_id,
        original_parameters=action.parameters,
    )
    approval.decide(approved=True, decided_by="approver-1")
    action.mark_ready(approval)
    assert action.status is ActionStatus.READY

    action.parameters["target_version"] = "v1.8.2"
    with pytest.raises(InvariantViolation, match="approval"):
        action.mark_ready(approval)


def test_expired_or_wrong_scope_approval_cannot_authorize_action() -> None:
    run_id = uuid4()
    action = Action(
        run_id=run_id,
        action_type="rollback",
        tool_name="rollback_deployment",
        parameters={"service": "payment-service", "target_version": "v1.8.3"},
        risk_level=RiskLevel.R2,
    )
    expired = ApprovalRequest(
        action_id=uuid4(),
        run_id=uuid4(),
        tool_name="rollback_deployment",
        original_parameters=action.parameters,
        expires_at=datetime.now(UTC) - timedelta(minutes=1),
    )

    with pytest.raises(InvariantViolation, match="expired"):
        expired.decide(approved=True, decided_by="approver-1")
    assert expired.status.value == "EXPIRED"
    with pytest.raises(InvariantViolation, match="approval"):
        action.mark_ready(expired)


def test_approval_tool_scope_and_empty_edited_parameters_are_explicit() -> None:
    run_id = uuid4()
    action = Action(
        run_id=run_id,
        action_type="restart",
        tool_name="restart_service",
        parameters={"service": "payment-service"},
        risk_level=RiskLevel.R1,
    )
    wrong_tool = ApprovalRequest(
        action_id=action.id,
        run_id=run_id,
        tool_name="rollback_deployment",
        original_parameters=action.parameters,
    )
    wrong_tool.decide(approved=True, decided_by="approver-1")
    with pytest.raises(InvariantViolation, match="approval"):
        action.mark_ready(wrong_tool)

    empty_edit = ApprovalRequest(
        action_id=action.id,
        run_id=run_id,
        tool_name=action.tool_name,
        original_parameters={"service": "payment-service", "mode": "safe"},
    )
    empty_edit.decide(approved=True, decided_by="approver-1", approved_parameters={})
    assert empty_edit.approved_parameters == {}
    assert empty_edit.status.value == "APPROVED_WITH_CHANGES"
    assert empty_edit.permits({}, action_id=action.id, run_id=run_id, tool_name=action.tool_name)


def test_r3_action_is_always_denied() -> None:
    action = Action(
        run_id=uuid4(),
        action_type="delete-data",
        tool_name="delete_data",
        parameters={"service": "payment-service"},
        risk_level=RiskLevel.R3,
    )

    with pytest.raises(InvariantViolation, match="R3"):
        action.mark_ready()
    assert action.status is ActionStatus.DENIED
