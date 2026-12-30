"""Desired behavior at command acknowledgement and policy checkpoint windows."""

import json
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4, uuid5

import pytest
from test_process_recovery import _run_worker

from agentops.checkpoint import FencedCheckpointSaver
from agentops.domain import Action, AgentRun, AgentRunStatus, ApprovalRequest, Incident, Severity
from agentops.persistence import (
    ActionRepository,
    ActionRow,
    AgentRunRepository,
    ApprovalRepository,
    ApprovalRequestRow,
    Database,
    EnvironmentReservationRepository,
    IncidentRepository,
    OutboxRow,
    RunBudgetRepository,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role
from agentops.worker import CommandWorker, DurableRuntimeFactory, RuntimeCommandExecutor
from agentops.worker.dispatch import DispatchMessage
from agentops.workflows.incident_triage import IncidentTriageRuntime


def _legacy_policy_ids(namespace, name):
    """Old versions gave proposals random IDs; other derived IDs stay stable."""
    return uuid4() if ":policy:" in name else uuid5(namespace, name)


def seed_command(tmp_path):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    incident = Incident(
        title="Recovery",
        description="Recovery",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(
        incident_id=incident.id, environment_id=simulator.environment_identity.environment_id
    )
    run.transition_to(AgentRunStatus.QUEUED)
    now = datetime.now(UTC)
    message = DispatchMessage(
        uuid4(),
        f"run:{run.id}:created",
        "run.created",
        "agent_run",
        str(run.id),
        {
            "run_id": str(run.id),
            "incident_id": str(incident.id),
            "environment_id": str(run.environment_id),
        },
        1,
    )
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)
        session.add(
            OutboxRow(
                id=str(message.event_id),
                event_key=message.event_key,
                event_type=message.event_type,
                aggregate_type=message.aggregate_type,
                aggregate_id=message.aggregate_id,
                payload_json=message.payload,
                created_at=now,
            )
        )
    factory = DurableRuntimeFactory(database, checkpoint_path=tmp_path / "checkpoint.sqlite")
    return database, simulator, run, message, now, factory


@pytest.mark.parametrize("phase,exit_code", [("publish-crash", 73), ("interrupt-crash", 74)])
def test_real_process_loss_at_policy_recovers_same_pair(tmp_path, phase, exit_code):
    database, simulator, run, _, _, _ = seed_command(tmp_path)
    kwargs = dict(
        database_url=str(database.engine.url),
        environment_id=run.environment_id,
        checkpoint_path=tmp_path / "checkpoint.sqlite",
        run_id=run.id,
    )
    try:
        crashed = _run_worker(tmp_path, phase=phase, **kwargs)
        assert crashed.returncode == exit_code, crashed.stderr
        with database.session() as session:
            original_action = session.query(ActionRow).one().id
            original_approval = session.query(ApprovalRequestRow).one().id
        time.sleep(0.25)
        restarted = _run_worker(tmp_path, phase="start", **kwargs)
        assert restarted.returncode == 0, restarted.stderr
        recovered = json.loads(restarted.stdout.strip().splitlines()[-1])
        assert recovered["status"] == "WAITING_FOR_APPROVAL", recovered
        with database.session() as session:
            assert session.query(ActionRow).one().id == original_action
            assert session.query(ApprovalRequestRow).one().id == original_approval
        final = _run_worker(tmp_path, phase="resume", **kwargs)
        assert final.returncode == 0, final.stderr
        assert json.loads(final.stdout.strip().splitlines()[-1])["status"] == "SUCCEEDED"
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        database.engine.dispose()


def test_start_command_loss_before_ack_recovers_durable_outcome(tmp_path):
    database, _, run, message, now, factory = seed_command(tmp_path)
    executor = RuntimeCommandExecutor(factory)

    def crash_before_ack(msg):
        result = executor(msg)
        assert result.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        raise KeyboardInterrupt("process loss before command ack")

    try:
        with pytest.raises(KeyboardInterrupt):
            CommandWorker(
                crash_before_ack, database=database, owner_id="first", clock=lambda: now
            ).handle(message)
        result = CommandWorker(
            executor,
            database=database,
            owner_id="recovery",
            max_attempts=2,
            clock=lambda: now + timedelta(minutes=2),
        ).handle(message)
        assert result.processed, result.reason
        with database.session() as session:
            event = session.get(OutboxRow, str(message.event_id))
            assert event.processed_at is not None
            assert (
                AgentRunRepository(session).require(run.id).status
                is AgentRunStatus.WAITING_FOR_APPROVAL
            )
            assert (
                session.query(ActionRow).count() == session.query(ApprovalRequestRow).count() == 1
            )
    finally:
        database.engine.dispose()


def test_real_process_loss_before_command_ack_replays_without_reexecution(tmp_path):
    database, _, run, message, now, factory = seed_command(tmp_path)
    try:
        crashed = _run_worker(
            tmp_path,
            database_url=str(database.engine.url),
            environment_id=run.environment_id,
            checkpoint_path=tmp_path / "checkpoint.sqlite",
            run_id=run.id,
            phase="ack-crash",
        )
        assert crashed.returncode == 75, crashed.stderr
        with database.session() as session:
            assert session.get(OutboxRow, str(message.event_id)).processed_at is None
            assert (
                AgentRunRepository(session).require(run.id).status
                is AgentRunStatus.WAITING_FOR_APPROVAL
            )
        result = CommandWorker(
            RuntimeCommandExecutor(factory),
            database=database,
            clock=lambda: now + timedelta(minutes=2),
        ).handle(message)
        assert result.processed, result.reason
        with database.session() as session:
            assert session.get(OutboxRow, str(message.event_id)).processed_at is not None
            assert (
                session.query(ActionRow).count() == session.query(ApprovalRequestRow).count() == 1
            )
    finally:
        database.engine.dispose()


def test_terminal_start_replay_preserves_next_run_reservation(tmp_path):
    database, simulator, run, message, now, factory = seed_command(tmp_path)
    executor = RuntimeCommandExecutor(factory)
    runtime = None
    try:
        executor(message)
        runtime = factory(message).runtime
        final = runtime.resume_approval(
            run_id=run.id, actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
        )
        assert final.run.status is AgentRunStatus.SUCCEEDED
        next_run = AgentRun(incident_id=run.incident_id, environment_id=run.environment_id)
        next_run.transition_to(AgentRunStatus.QUEUED)
        with database.session() as session:
            AgentRunRepository(session).save(next_run)
            EnvironmentReservationRepository(session).acquire(
                run.environment_id,
                next_run.id,
                generation=simulator.environment_identity.generation,
                now=now,
            )
        identity = simulator.environment_identity
        replay = executor(message)
        assert replay.run.status is AgentRunStatus.SUCCEEDED and replay.state["replayed"]
        with database.session() as session:
            assert EnvironmentReservationRepository(session).require_for_environment(
                run.environment_id
            ).run_id == str(next_run.id)
        assert simulator.environment_identity == identity
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        if runtime is not None:
            runtime.close()
        database.engine.dispose()


def test_ambiguous_published_proposal_blocks_without_creating_a_third(tmp_path, monkeypatch):
    database, _, run, message, _, factory = seed_command(tmp_path)
    runtime = factory(message).runtime
    policy = runtime._policy_gate

    def crash_after_publish(state):
        policy(state)
        raise KeyboardInterrupt("loss before policy checkpoint")

    runtime._policy_gate = crash_after_publish
    monkeypatch.setattr("agentops.workflows.incident_triage.graph.uuid5", _legacy_policy_ids)
    try:
        with pytest.raises(KeyboardInterrupt):
            runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        monkeypatch.undo()
        original = runtime.current_action
        second = Action(
            run_id=run.id,
            action_type=original.action_type,
            tool_name=original.tool_name,
            parameters=original.parameters,
            risk_level=original.risk_level,
        )
        approval = ApprovalRequest(
            action_id=second.id,
            run_id=run.id,
            tool_name=second.tool_name,
            original_parameters=second.parameters,
        )
        with database.session() as session:
            ActionRepository(session).save(second)
            ApprovalRepository(session).save(approval)
        runtime.close()
        recovery = factory(message).runtime
        try:
            final = recovery.run_existing(run_id=run.id, environment_id=run.environment_id)
        finally:
            recovery.close()
        assert final.run.status is AgentRunStatus.BLOCKED
        with database.session() as session:
            assert (
                session.query(ActionRow).count() == session.query(ApprovalRequestRow).count() == 2
            )
    finally:
        runtime.close()
        database.engine.dispose()


@pytest.mark.parametrize("before_checkpoint", [False, True])
@pytest.mark.parametrize("legacy_ids", [False, True])
def test_running_recovery_restores_one_pending_action(
    tmp_path, before_checkpoint, legacy_ids, monkeypatch
):
    database, _, run, message, _, factory = seed_command(tmp_path)
    first = factory(message).runtime
    if legacy_ids:
        monkeypatch.setattr("agentops.workflows.incident_triage.graph.uuid5", _legacy_policy_ids)
    if before_checkpoint:
        original = first._policy_gate

        def crash_after_publish(state):
            original(state)
            raise KeyboardInterrupt("loss after publication before policy checkpoint")

        first._policy_gate = crash_after_publish
    else:

        def crash_before_interrupt(state):
            raise KeyboardInterrupt("loss after policy checkpoint")

        first._human_approval_interrupt = crash_before_interrupt
    try:
        with pytest.raises(KeyboardInterrupt):
            first.run_existing(run_id=run.id, environment_id=run.environment_id)
        first.close()
        monkeypatch.undo()
        final = RuntimeCommandExecutor(factory)(message)
        assert final.run.status is AgentRunStatus.WAITING_FOR_APPROVAL, final.state
        with database.session() as session:
            assert (
                session.query(ActionRow).count() == session.query(ApprovalRequestRow).count() == 1
            )
    finally:
        first.close()
        database.engine.dispose()


def _lose_worker(database, factory, message, now, monkeypatch, target, name, crash):
    with monkeypatch.context() as patch:
        patch.setattr(target, name, crash)
        with pytest.raises(SystemExit, match="worker loss"):
            CommandWorker(
                RuntimeCommandExecutor(factory), database=database, clock=lambda: now
            ).handle(message)


@pytest.mark.parametrize("point", ["running_commit", "input_checkpoint", "state_checkpoint"])
def test_worker_loss_before_first_step_starts_the_run_again(tmp_path, monkeypatch, point):
    database, simulator, run, message, now, factory = seed_command(tmp_path)
    if point == "running_commit":
        target, name = IncidentTriageRuntime, "_persist_entities"
        persist = IncidentTriageRuntime._persist_entities

        def crash(self, **kwargs):
            persist(self, **kwargs)
            if self._run.status is AgentRunStatus.RUNNING:
                raise SystemExit("worker loss")
    else:
        target, name = FencedCheckpointSaver, "put"
        put = FencedCheckpointSaver.put
        saved = []

        def crash(self, *args, **kwargs):
            # LangGraph may write the next checkpoint before the error surfaces.
            limit = 1 if point == "input_checkpoint" else 2
            if len(saved) < limit:
                saved.append(put(self, *args, **kwargs))
            if len(saved) < limit:
                return saved[-1]
            raise SystemExit("worker loss")

    try:
        _lose_worker(database, factory, message, now, monkeypatch, target, name, crash)
        with database.session() as session:
            assert AgentRunRepository(session).require(run.id).status is AgentRunStatus.RUNNING
            budget = RunBudgetRepository(session).require(run.id)
            assert (budget.active_started_at is not None) == (point != "running_commit")
            if budget.active_started_at is not None:
                # The replacement worker arrives long after the active time limit.
                budget.active_started_at = now - timedelta(hours=1)
        executor = RuntimeCommandExecutor(factory)
        result = CommandWorker(
            executor, database=database, clock=lambda: now + timedelta(minutes=2)
        ).handle(message)
        assert result.processed, result.reason
        with database.session() as session:
            recovered = AgentRunRepository(session).require(run.id)
            assert recovered.status is AgentRunStatus.WAITING_FOR_APPROVAL
            assert (
                session.query(ActionRow).count() == session.query(ApprovalRequestRow).count() == 1
            )
        runtime = factory(message).runtime
        try:
            final = runtime.resume_approval(
                run_id=run.id, actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
            )
        finally:
            runtime.close()
        assert final.run.status is AgentRunStatus.SUCCEEDED
        assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    finally:
        database.engine.dispose()


def test_lost_checkpoint_after_real_work_is_still_rejected(tmp_path, monkeypatch):
    database, _, run, message, now, factory = seed_command(tmp_path)

    def crash(self, state):
        raise SystemExit("worker loss")

    try:
        _lose_worker(
            database, factory, message, now, monkeypatch, IncidentTriageRuntime, "_triage", crash
        )
        for path in tmp_path.glob("checkpoint.sqlite*"):
            path.unlink()
        result = CommandWorker(
            RuntimeCommandExecutor(factory),
            database=database,
            clock=lambda: now + timedelta(minutes=2),
        ).handle(message)
        assert not result.processed
        with database.session() as session:
            error = session.get(OutboxRow, str(message.event_id)).processing_error_message
            assert "checkpoint_missing" in error
            assert session.query(ActionRow).count() == 0
    finally:
        database.engine.dispose()
