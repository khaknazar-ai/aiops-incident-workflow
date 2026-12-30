from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentops.api.main import create_app
from agentops.persistence import AgentRunRepository, CommandOutcomeRow, Database, OutboxRow
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.worker.dispatch import FakePublisher, OutboxDispatcher
from agentops.worker.runtime import DurableRuntimeFactory
from agentops.worker.tasks import CommandWorker, RuntimeCommandExecutor


def _slice(tmp_path: Path) -> tuple[TestClient, Database, PersistentSimulator, Path]:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    app = create_app(
        database,
        api_keys={
            "admin-key": {"actor_id": "admin-1", "role": "admin"},
            "approver-key": {"actor_id": "approver-1", "role": "approver"},
        },
        auto_create_schema=False,
    )
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    return TestClient(app), database, simulator, checkpoint_path


def _run_vertical_slice(
    tmp_path: Path, decision: str
) -> tuple[dict, Database, PersistentSimulator]:
    client, database, simulator, checkpoint_path = _slice(tmp_path)
    context = simulator.incident_context()
    admin = {"X-API-Key": "admin-key"}
    incident = client.post(
        "/api/v1/incidents",
        headers=admin,
        json={
            "title": context["title"],
            "description": context["description"],
            "service_name": context["service_name"],
            "severity": "SEV2",
        },
    )
    assert incident.status_code == 201
    incident_id = incident.json()["id"]
    run = client.post(
        f"/api/v1/incidents/{incident_id}/runs",
        headers=admin,
        json={
            "environment_id": str(simulator.environment_identity.environment_id),
            "scenario": ScenarioName.BAD_DEPLOYMENT.value,
        },
    )
    assert run.status_code == 202
    run_id = run.json()["id"]

    publisher = FakePublisher()
    dispatcher = OutboxDispatcher(
        database,
        publisher,
        owner_id="offline-dispatcher",
        base_retry_delay_seconds=0,
    )
    initial_dispatch = dispatcher.dispatch_once()
    assert initial_dispatch.published == 2
    worker = CommandWorker(
        RuntimeCommandExecutor(DurableRuntimeFactory(database, checkpoint_path=checkpoint_path)),
        database=database,
        owner_id="offline-worker",
        base_retry_delay_seconds=0,
    )
    initial_messages = list(publisher.messages)
    initial_results = [worker.handle(message) for message in initial_messages]
    assert all(result.processed for result in initial_results)
    with database.session() as session:
        ignored_outcomes = [
            row
            for row in session.query(CommandOutcomeRow).all()
            if row.event_type == "incident.created"
        ]
        assert len(ignored_outcomes) == 1
        assert ignored_outcomes[0].result_json["value"]["ignored"] is True

    approvals = client.get("/api/v1/approvals", headers=admin)
    assert approvals.status_code == 200
    approval_id = approvals.json()[0]["id"]
    decision_response = client.post(
        f"/api/v1/approvals/{approval_id}/{decision}",
        headers={"X-API-Key": "approver-key"},
        json={"reason": f"offline {decision} decision"},
    )
    assert decision_response.status_code == 200

    before_approval_messages = len(publisher.messages)
    approval_dispatch = dispatcher.dispatch_once()
    assert approval_dispatch.published == 2
    approval_messages = publisher.messages[before_approval_messages:]
    approval_results = [worker.handle(message) for message in approval_messages]
    assert all(result.processed for result in approval_results)

    run_read = client.get(f"/api/v1/runs/{run_id}", headers=admin)
    assert run_read.status_code == 200
    state_read = client.get(f"/api/v1/runs/{run_id}/state", headers=admin)
    assert state_read.status_code == 200
    approval_read = client.get(f"/api/v1/approvals/{approval_id}", headers=admin)
    assert approval_read.status_code == 200

    # Re-delivering a command event is fenced by the durable processing claim.
    duplicate = worker.handle(approval_messages[0])
    assert duplicate.processed is False
    assert duplicate.reason == "duplicate"

    with database.session() as session:
        run_row = AgentRunRepository(session).require(run_id)
        outcomes = session.query(CommandOutcomeRow).all()
        outbox = session.query(OutboxRow).all()
        assert run_row.status.value in {"SUCCEEDED", "BLOCKED"}
        assert len(outcomes) == 4
        assert all(row.processed_at is not None for row in outbox)

    persisted_simulator = PersistentSimulator(
        database, simulator.environment_identity.environment_id
    )
    return (
        {
            "run": run_read.json(),
            "state": state_read.json(),
            "approval": approval_read.json(),
            "service": persisted_simulator.get_service_status("payment-service"),
            "rollback_logs": persisted_simulator.search_logs("payment-service", "rolled back", 20)[
                "entries"
            ],
        },
        database,
        persisted_simulator,
    )


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_http_outbox_worker_approval_vertical_slice(tmp_path: Path, decision: str) -> None:
    result, _database, _simulator = _run_vertical_slice(tmp_path, decision)

    if decision == "approve":
        assert result["run"]["status"] == "SUCCEEDED"
        assert result["state"]["status"] == "SUCCEEDED"
        assert result["approval"]["status"] == "APPROVED"
        assert result["service"]["version"] == "v1.8.3"
        assert len(result["rollback_logs"]) == 1
    else:
        assert result["run"]["status"] == "BLOCKED"
        assert result["state"]["status"] == "BLOCKED"
        assert result["approval"]["status"] == "REJECTED"
        assert result["service"]["version"] == "v1.8.4"
        assert result["rollback_logs"] == []
