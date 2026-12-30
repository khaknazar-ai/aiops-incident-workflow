from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from agentops.api.main import create_app
from agentops.approvals import ApprovalDecisionService
from agentops.domain import AgentRunStatus
from agentops.llm import FakeLLMClient, LLMProviderError
from agentops.persistence import (
    AgentRunRepository,
    ApprovalDecisionRepository,
    ApprovalRepository,
    ApprovalRequestRow,
    Database,
    RunLeaseFencedError,
    RunLeaseRepository,
    RunLeaseRow,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime


def runtime_setup(tmp_path):
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=tmp_path / "checkpoint.sqlite",
    )
    return database, simulator, runtime


@pytest.mark.parametrize("takeover", [False, True])
def test_slow_checkpoint_read_renews_only_the_current_generation(tmp_path, takeover):
    database, simulator, runtime = runtime_setup(tmp_path)
    now = [datetime.now(UTC)]
    runtime._lease_clock = lambda: now[0]
    validate = runtime._validate_checkpoint_compatibility
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

        def slow_validation():
            validate()
            now[0] += timedelta(seconds=31)
            if takeover:
                with database.session() as session:
                    RunLeaseRepository(session).acquire(
                        pending.run.id, owner_id="replacement", now=now[0], ttl_seconds=30
                    )

        runtime._validate_checkpoint_compatibility = slow_validation
        if takeover:
            with pytest.raises(RunLeaseFencedError):
                runtime.resume_approval(
                    actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
                )
            assert simulator.mutation_history() == ()
            with database.session() as session:
                assert (
                    ApprovalDecisionRepository(session).get_for_approval(
                        runtime.current_approval.id
                    )
                    is None
                )
        else:
            result = runtime.resume_approval(
                actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
            )
            assert result.run.status is AgentRunStatus.SUCCEEDED
            assert len(simulator.mutation_history()) == 1
    finally:
        runtime.close()
        database.engine.dispose()


def test_api_rejects_new_approval_after_cancel(tmp_path):
    database, simulator, runtime = runtime_setup(tmp_path)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        approval_id = runtime.current_approval.id
        client = TestClient(
            create_app(database, api_keys={"admin-key": {"actor_id": "admin", "role": "admin"}})
        )
        headers = {"X-API-Key": "admin-key"}
        assert (
            client.post(f"/api/v1/runs/{pending.run.id}/cancel", headers=headers).status_code == 202
        )
        response = client.post(f"/api/v1/approvals/{approval_id}/approve", headers=headers, json={})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "RunCancelled"
        assert simulator.mutation_history() == ()
        with database.session() as session:
            assert ApprovalDecisionRepository(session).get_for_approval(approval_id) is None
    finally:
        runtime.close()
        database.engine.dispose()


@pytest.mark.parametrize("takeover", [False, True])
def test_slow_terminal_checkpoint_replay_renews_only_current_generation(tmp_path, takeover):
    database, simulator, runtime = runtime_setup(tmp_path)
    now = [datetime.now(UTC)]
    runtime._lease_clock = lambda: now[0]
    actor = Actor(actor_id="approver", role=Role.APPROVER)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        runtime.resume_approval(actor=actor, approved=True)
        validate = runtime._validate_checkpoint_compatibility

        def slow_validation():
            validate()
            now[0] += timedelta(seconds=31)
            if takeover:
                with database.session() as session:
                    RunLeaseRepository(session).acquire(
                        pending.run.id, owner_id="replacement", now=now[0], ttl_seconds=30
                    )

        runtime._validate_checkpoint_compatibility = slow_validation
        if takeover:
            with pytest.raises(RunLeaseFencedError):
                runtime.resume_approval(actor=actor, approved=True)
        else:
            replay = runtime.resume_approval(actor=actor, approved=True)
            assert replay.run.status is AgentRunStatus.SUCCEEDED
        assert len(simulator.mutation_history()) == 1
    finally:
        runtime.close()
        database.engine.dispose()


@pytest.mark.parametrize("provider_fails", [False, True])
def test_cancel_during_provider_review_is_retained_and_observed(tmp_path, provider_fails):
    database, _, runtime = runtime_setup(tmp_path)

    class CancellingLLM(FakeLLMClient):
        def generate_structured(self, **kwargs):
            if kwargs["task"] == "review":
                with database.session() as session:
                    durable = AgentRunRepository(session).require(runtime._run.id)
                    durable.request_cancel()
                    AgentRunRepository(session).save(durable)
                if provider_fails:
                    raise LLMProviderError("LLMUnavailable", "provider unavailable")
            return super().generate_structured(**kwargs)

    runtime.llm = CancellingLLM()
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        final = runtime.resume_approval(
            actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
        )
        assert final.run.status is AgentRunStatus.CANCELLED
        with database.session() as session:
            assert (
                AgentRunRepository(session).require(pending.run.id).cancel_requested_at is not None
            )
    finally:
        runtime.close()
        database.engine.dispose()


def test_decision_between_publication_and_pause_is_not_reversed(tmp_path):
    database, _, runtime = runtime_setup(tmp_path)
    original = runtime._persist_entities

    def decide_before_pause(*, check_lease=True):
        if runtime._run.status is AgentRunStatus.WAITING_FOR_APPROVAL:
            ApprovalDecisionService(database).decide(
                runtime.current_approval.id,
                actor_id="approver",
                actor_role="approver",
                approved=True,
            )
        return original(check_lease=check_lease)

    runtime._persist_entities = decide_before_pause
    try:
        runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        with database.session() as session:
            approval = ApprovalRepository(session).require(runtime.current_approval.id)
            decision = ApprovalDecisionRepository(session).get_for_approval(approval.id)
            assert approval.status.value == decision.status == "APPROVED"
        runtime._persist_entities = original
        final = runtime.resume_approval(
            actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
        )
        assert final.run.status is AgentRunStatus.SUCCEEDED
    finally:
        runtime.close()
        database.engine.dispose()


def test_legacy_pending_projection_is_repaired_from_immutable_decision(tmp_path):
    database, _, runtime = runtime_setup(tmp_path)
    try:
        runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        stale = runtime.current_approval.model_copy(deep=True)
        decision = ApprovalDecisionService(database).decide(
            stale.id, actor_id="approver", actor_role="approver", approved=True
        )
        with database.session() as session:
            session.execute(
                update(ApprovalRequestRow)
                .where(ApprovalRequestRow.id == str(stale.id))
                .values(status="PENDING", decided_by=None, decided_at=None)
            )
        with database.session() as session:
            assert ApprovalRepository(session).require(stale.id).status.value == "APPROVED"
            assert ApprovalRepository(session).save(stale).status.value == "APPROVED"
        replay = ApprovalDecisionService(database).decide(
            stale.id, actor_id="approver", actor_role="approver", approved=True
        )
        assert replay.replayed and replay.decision_id == decision.decision_id
        with database.session() as session:
            assert session.get(ApprovalRequestRow, str(stale.id)).status == "APPROVED"
        final = runtime.resume_approval(
            actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
        )
        assert final.run.status is AgentRunStatus.SUCCEEDED
    finally:
        runtime.close()
        database.engine.dispose()


def test_cancel_committed_before_final_success_save_wins(tmp_path):
    database, _, runtime = runtime_setup(tmp_path)
    original = runtime._persist_entities
    fired = False

    def cancel_before_terminal_save(*, check_lease=True):
        nonlocal fired
        if not fired and runtime._run.status is AgentRunStatus.SUCCEEDED:
            fired = True
            with database.session() as session:
                durable = AgentRunRepository(session).require(runtime._run.id)
                durable.request_cancel()
                AgentRunRepository(session).save(durable)
        return original(check_lease=check_lease)

    try:
        runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        runtime._persist_entities = cancel_before_terminal_save
        final = runtime.resume_approval(
            actor=Actor(actor_id="approver", role=Role.APPROVER), approved=True
        )
        assert fired and final.run.status is AgentRunStatus.CANCELLED
        with database.session() as session:
            saved = AgentRunRepository(session).require(final.run.id)
            assert (
                saved.status is AgentRunStatus.CANCELLED and saved.cancel_requested_at is not None
            )
    finally:
        runtime.close()
        database.engine.dispose()


def test_cached_old_lease_cannot_admit_a_write_after_takeover(tmp_path):
    database, _, runtime = runtime_setup(tmp_path)
    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    now = datetime.now(UTC)
    with database.session() as session:
        lease = RunLeaseRepository(session).acquire(
            pending.run.id, owner_id="old", now=now, ttl_seconds=1
        )
        generation = lease.generation
    try:
        with pytest.raises(RunLeaseFencedError), database.session() as old_session:
            old_repo = RunLeaseRepository(old_session)
            cached = old_repo.require(pending.run.id)
            assert cached.owner_id == "old"
            with database.session() as new_session:
                RunLeaseRepository(new_session).acquire(
                    pending.run.id,
                    owner_id="new",
                    now=now + timedelta(seconds=2),
                    ttl_seconds=30,
                )
            old_repo.renew(
                pending.run.id,
                owner_id="old",
                generation=generation,
                now=now + timedelta(seconds=3),
                ttl_seconds=30,
            )
            pending.run.last_error_message = "must not commit"
            AgentRunRepository(old_session).save(pending.run)
        with database.session() as session:
            assert (
                AgentRunRepository(session).require(pending.run.id).last_error_message
                != "must not commit"
            )
            assert RunLeaseRepository(session).require(pending.run.id).owner_id == "new"
    finally:
        runtime.close()
        database.engine.dispose()


def test_takeover_after_external_guard_cannot_commit_backend_effect(tmp_path):
    database, simulator, runtime = runtime_setup(tmp_path)
    try:
        pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
        now = datetime.now(UTC)
        runtime._lease_clock = lambda: now
        runtime._lease_ttl_seconds = 1
        runtime._acquire_lease()
        original = runtime.simulator._transaction_guard

        def takeover_then_guard(session):
            # SQLite serializes writers globally; inject the ownership change in
            # this transaction to exercise the actual backend transaction fence.
            session.execute(
                update(RunLeaseRow)
                .where(RunLeaseRow.run_id == str(pending.run.id))
                .values(owner_id="new", generation=runtime._lease_generation + 1)
            )
            original(session)

        runtime.simulator._transaction_guard = takeover_then_guard
        with pytest.raises(RunLeaseFencedError):
            runtime.simulator.rollback_deployment("payment-service", "v1.8.3", "stale-effect")
        assert simulator.get_mutation_receipt("stale-effect") is None
        assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"
    finally:
        runtime._release_lease()
        runtime.close()
        database.engine.dispose()
