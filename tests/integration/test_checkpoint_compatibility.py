from pathlib import Path

import pytest

from agentops.checkpoint import CheckpointCompatibilityError
from agentops.domain import ApprovalStatus
from agentops.persistence import (
    AgentRunRepository,
    ApprovalDecisionRepository,
    ApprovalRepository,
    CheckpointRepository,
    Database,
)
from agentops.simulator import PersistentSimulator, ScenarioName, Simulator
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage.graph import IncidentTriageRuntime


def _runtime(
    tmp_path: Path, simulator: Simulator, database: Database, **kwargs: object
) -> IncidentTriageRuntime:
    return IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
        **kwargs,
    )


def test_checkpoint_metadata_binds_pending_run_scope(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = _runtime(tmp_path, simulator, database)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        runtime.close()

    with database.session() as session:
        metadata = CheckpointRepository(session).get_for_run(pending.run.id)
        assert metadata is not None
        assert metadata.checkpoint_kind == "approval_interrupt"
        assert metadata.thread_id == pending.run.thread_id
        assert metadata.checkpoint_id
        assert metadata.action_id == pending.state["proposed_action"]["action_id"]
        assert metadata.approval_id == pending.state["proposed_action"]["approval_request_id"]
        assert metadata.decision_id is None

    runtime2 = _runtime(tmp_path, simulator, database)
    try:
        resumed = runtime2.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
    finally:
        runtime2.close()

    assert resumed.run.id == pending.run.id
    assert resumed.run.status.value == "SUCCEEDED"
    with database.session() as session:
        metadata = CheckpointRepository(session).get_for_run(pending.run.id)
        assert metadata is not None
        assert metadata.checkpoint_kind == "workflow_resumed"
        assert metadata.decision_id is not None


def test_missing_checkpoint_metadata_blocks_before_decision(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = _runtime(tmp_path, simulator, database)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        runtime.close()

    with database.session() as session:
        metadata = CheckpointRepository(session).get_for_run(pending.run.id)
        assert metadata is not None
        session.delete(metadata)

    runtime2 = _runtime(tmp_path, simulator, database)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="metadata is missing"):
            runtime2.resume_approval(
                actor=Actor(actor_id="approver-1", role=Role.APPROVER),
                approved=True,
                run_id=pending.run.id,
            )
    finally:
        runtime2.close()

    with database.session() as session:
        approval = ApprovalRepository(session).get_for_run(pending.run.id)
        assert approval is not None
        assert approval.status is ApprovalStatus.PENDING
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"


@pytest.mark.parametrize(
    "field,value", [("workflow_version", "9.9.9"), ("checkpoint_id", "unrelated-checkpoint")]
)
def test_checkpoint_version_tamper_blocks_before_decision(tmp_path: Path, field, value) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = _runtime(tmp_path, simulator, database)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    finally:
        runtime.close()

    with database.session() as session:
        metadata = CheckpointRepository(session).get_for_run(pending.run.id)
        assert metadata is not None
        setattr(metadata, field, value)

    runtime2 = _runtime(tmp_path, simulator, database)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="lineage"):
            runtime2.resume_approval(
                actor=Actor(actor_id="approver-1", role=Role.APPROVER),
                approved=True,
                run_id=pending.run.id,
            )
    finally:
        runtime2.close()

    with database.session() as session:
        approval = ApprovalRepository(session).get_for_run(pending.run.id)
        assert approval is not None
        assert approval.status is ApprovalStatus.PENDING
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"


def test_approval_commit_crash_replays_decision_and_effect_once(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    points: list[str] = []

    def crash(point: str) -> None:
        if point == "after_approval_commit":
            points.append(point)
            raise RuntimeError("controlled crash")

    runtime = _runtime(tmp_path, simulator, database, fault_injector=crash)
    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    with pytest.raises(RuntimeError, match="controlled crash"):
        runtime.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
    runtime.close()

    assert points == ["after_approval_commit"]
    with database.session() as session:
        approval = ApprovalRepository(session).get_for_run(pending.run.id)
        assert approval is not None
        assert approval.status is ApprovalStatus.APPROVED
        decision = ApprovalDecisionRepository(session).get_for_approval(approval.id)
        assert decision is not None
        metadata = CheckpointRepository(session).get_for_run(pending.run.id)
        assert metadata is not None
        assert metadata.decision_id == decision.id
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"

    runtime2 = _runtime(tmp_path, simulator, database)
    try:
        resumed = runtime2.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
    finally:
        runtime2.close()

    assert resumed.run.status.value == "SUCCEEDED"
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"
    assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1


def test_post_checkpoint_crash_finalizes_without_replaying_graph(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)

    def crash(point: str) -> None:
        if point == "after_graph_checkpoint":
            raise RuntimeError("post-checkpoint crash")

    runtime = _runtime(tmp_path, simulator, database, fault_injector=crash)
    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    with pytest.raises(RuntimeError, match="post-checkpoint crash"):
        runtime.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
    runtime.close()

    assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"
    with database.session() as session:
        run = AgentRunRepository(session).require(pending.run.id)
        assert run.status.value == "RUNNING"
        approval = ApprovalRepository(session).get_for_run(pending.run.id)
        assert approval is not None
        assert approval.status is ApprovalStatus.APPROVED
        decision = ApprovalDecisionRepository(session).get_for_approval(approval.id)
        assert decision is not None
        metadata = CheckpointRepository(session).get_for_run(pending.run.id)
        assert metadata is not None
        assert metadata.checkpoint_kind == "workflow_resumed"
        assert metadata.decision_id == decision.id

    runtime2 = _runtime(tmp_path, simulator, database)
    try:
        recovered = runtime2.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
    finally:
        runtime2.close()

    assert recovered.run.status.value == "SUCCEEDED"
    assert recovered.state["final_outcome"] == "resolved"
    assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
