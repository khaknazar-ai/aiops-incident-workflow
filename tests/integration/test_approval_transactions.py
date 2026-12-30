from __future__ import annotations

import pytest

from agentops.approvals import ApprovalDecisionService
from agentops.domain import (
    Action,
    AgentRun,
    AgentRunStatus,
    ApprovalRequest,
    ApprovalStatus,
    Incident,
    InvariantViolation,
    RiskLevel,
    Severity,
)
from agentops.persistence import (
    ActionRepository,
    AgentRunRepository,
    ApprovalDecisionConflictError,
    ApprovalDecisionRow,
    ApprovalRepository,
    AuditEventRow,
    Database,
    IncidentRepository,
    OutboxRow,
)


def _pending_approval(database: Database) -> ApprovalRequest:
    incident = Incident(
        title="Approval transaction",
        description="approval must be durable",
        service_name="payments",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(incident_id=incident.id)
    action = Action(
        run_id=run.id,
        action_type="rollback",
        tool_name="rollback_deployment",
        parameters={"service": "payments", "target_version": "v1.8.3"},
        risk_level=RiskLevel.R2,
    )
    approval = ApprovalRequest(
        action_id=action.id,
        run_id=run.id,
        tool_name=action.tool_name,
        original_parameters=action.parameters,
    )
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        ActionRepository(session).save(action)
        ApprovalRepository(session).save(approval)
    return approval


@pytest.mark.parametrize("approved", [True, False])
@pytest.mark.parametrize("terminal", [True, False])
def test_new_decision_after_cancel_intent_leaves_no_rows(approved, terminal):
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    approval = _pending_approval(database)
    try:
        with database.session() as session:
            run = AgentRunRepository(session).require(approval.run_id)
            run.transition_to(AgentRunStatus.QUEUED)
            run.transition_to(AgentRunStatus.RUNNING)
            run.request_cancel()
            if terminal:
                run.transition_to(AgentRunStatus.CANCELLED)
            AgentRunRepository(session).save(run)
        with pytest.raises(InvariantViolation, match="cancelled"):
            ApprovalDecisionService(database).decide(
                approval.id, actor_id="approver-1", actor_role="approver", approved=approved
            )
        with database.session() as session:
            assert ApprovalRepository(session).require(approval.id).status is ApprovalStatus.PENDING
            assert session.query(ApprovalDecisionRow).count() == 0
            assert session.query(AuditEventRow).count() == 0
            assert session.query(OutboxRow).count() == 0
    finally:
        database.engine.dispose()


def test_historical_identical_decision_can_replay_after_cancellation():
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    approval = _pending_approval(database)
    service = ApprovalDecisionService(database)
    arguments = dict(actor_id="approver-1", actor_role="approver", approved=True)
    try:
        first = service.decide(approval.id, **arguments)
        with database.session() as session:
            run = AgentRunRepository(session).require(approval.run_id)
            run.transition_to(AgentRunStatus.QUEUED)
            run.request_cancel()
            run.transition_to(AgentRunStatus.CANCELLED)
            AgentRunRepository(session).save(run)
        replay = service.decide(approval.id, **arguments)
        assert replay.replayed and replay.decision_id == first.decision_id
        with database.session() as session:
            assert session.query(ApprovalDecisionRow).count() == 1
            assert session.query(AuditEventRow).count() == 1
            assert session.query(OutboxRow).count() == 2
    finally:
        database.engine.dispose()


def test_approval_decision_commits_approval_audit_and_outbox_once() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    approval = _pending_approval(database)
    service = ApprovalDecisionService(database)

    first = service.decide(
        approval.id,
        actor_id="approver-1",
        actor_role="approver",
        approved=True,
        approved_parameters={"service": "payments", "target_version": "v1.8.2"},
        reason="rollback window approved",
    )
    second = service.decide(
        approval.id,
        actor_id="approver-1",
        actor_role="approver",
        approved=True,
        approved_parameters={"service": "payments", "target_version": "v1.8.2"},
        reason="rollback window approved",
    )

    assert first.replayed is False
    assert second.replayed is True
    assert second.decision_id == first.decision_id
    assert first.approval.status is ApprovalStatus.APPROVED_WITH_CHANGES
    with database.session() as session:
        stored = ApprovalRepository(session).require(approval.id)
        assert stored.status is ApprovalStatus.APPROVED_WITH_CHANGES
        assert stored.approved_parameters == {"service": "payments", "target_version": "v1.8.2"}
        assert session.query(ApprovalDecisionRow).count() == 1
        assert session.query(AuditEventRow).count() == 1
        assert session.query(OutboxRow).count() == 2
        decision_event = session.query(OutboxRow).filter_by(event_type="approval.decided").one()
        wakeup_event = session.query(OutboxRow).filter_by(event_type="run.approval_wakeup").one()
        assert wakeup_event.payload_json["wakeup_for_event_key"] == decision_event.event_key
        assert wakeup_event.payload_json["run_id"] == str(approval.run_id)

    with pytest.raises(ApprovalDecisionConflictError):
        service.decide(
            approval.id,
            actor_id="approver-2",
            actor_role="approver",
            approved=False,
            reason="changed decision",
        )


def test_invalid_approval_decision_leaves_no_partial_rows() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    approval = _pending_approval(database)
    service = ApprovalDecisionService(database)

    with pytest.raises(InvariantViolation):
        service.decide(
            approval.id,
            actor_id="operator-1",
            actor_role="operator",
            approved=True,
        )

    with database.session() as session:
        assert ApprovalRepository(session).require(approval.id).status is ApprovalStatus.PENDING
        assert session.query(ApprovalDecisionRow).count() == 0
        assert session.query(AuditEventRow).count() == 0
        assert session.query(OutboxRow).count() == 0


def test_rejected_decision_is_committed_with_no_approved_parameters() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    approval = _pending_approval(database)
    result = ApprovalDecisionService(database).decide(
        approval.id,
        actor_id="approver-1",
        actor_role="approver",
        approved=False,
        reason="maintenance window is closed",
    )

    assert result.approval.status is ApprovalStatus.REJECTED
    assert result.approval.approved_parameters is None
    with database.session() as session:
        stored = session.query(ApprovalDecisionRow).one()
        assert stored.status == ApprovalStatus.REJECTED.value
        assert stored.approved_parameters_json is None
        assert (
            session.query(AuditEventRow)
            .filter_by(event_key=f"approval:{approval.id}:decision:1")
            .count()
            == 1
        )
