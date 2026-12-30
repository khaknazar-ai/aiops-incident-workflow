"""New CPU-only runtime/state admission scenarios on disposable SQLite."""

import json
import sqlite3
from copy import deepcopy
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from test_model_configuration_recovery import _runtime, _seed

from agentops.api.main import create_app
from agentops.checkpoint import CheckpointCompatibilityError
from agentops.domain import AgentRunStatus, ApprovalStatus
from agentops.llm import FakeLLMClient, ModelConfig
from agentops.persistence import (
    AgentRunRepository,
    AgentRunRow,
    ApprovalDecisionRow,
    ApprovalRepository,
    AuditEventRow,
    CheckpointRepository,
    Database,
    HypothesisLineageRepository,
    HypothesisVersionRow,
    IncidentRepository,
    RunBudgetRepository,
    RunLeaseFencedError,
    RunLeaseRepository,
    SimulationReceiptRow,
)
from agentops.simulator import PersistentSimulator, ScenarioName
from agentops.tools import Actor, Role, ToolGateway
from agentops.worker.dispatch import FakePublisher, OutboxDispatcher
from agentops.worker.runtime import DurableRuntimeFactory
from agentops.worker.tasks import CommandWorker, RuntimeCommandExecutor
from agentops.workflows.incident_triage import IncidentTriageRuntime

CANARY = "fictional-private-checkpoint-CANARY"
APPROVER = Actor(actor_id="contract-reviewer", role=Role.APPROVER)

ADMIN = {"X-API-Key": "public-contract-admin"}
APPROVER_HEADERS = {"X-API-Key": "public-contract-approver"}


def _app(database):
    return create_app(
        database,
        api_keys={
            "public-contract-admin": {"actor_id": "fixture-admin", "role": "admin"},
            "public-contract-approver": {"actor_id": "fixture-approver", "role": "approver"},
        },
        auto_create_schema=False,
    )


def _worker(database, path, clients, *, config=None):
    def provider():
        client = FakeLLMClient()
        clients.append(client)
        return client

    return CommandWorker(
        RuntimeCommandExecutor(
            DurableRuntimeFactory(
                database,
                checkpoint_path=path,
                llm_factory=provider,
                model_config=config,
            )
        ),
        database=database,
        owner_id="contract-fixture-worker",
        base_retry_delay_seconds=0,
    )


def test_public_api_worker_reopen_resume_keeps_lineage_budgets_and_one_effect(tmp_path):
    url = f"sqlite+pysqlite:///{(tmp_path / 'public.sqlite').as_posix()}"
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    database = Database(url)
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    clients = []
    publisher = FakePublisher()
    with TestClient(_app(database)) as client:
        incident = client.post(
            "/api/v1/incidents",
            headers=ADMIN,
            json={
                "title": "Runtime compatibility fixture",
                "description": "Fictional fixture",
                "service_name": "payment-service",
                "severity": "SEV2",
            },
        )
        assert incident.status_code == 201
        created = client.post(
            f"/api/v1/incidents/{incident.json()['id']}/runs",
            headers=ADMIN,
            json={
                "environment_id": str(simulator.environment_identity.environment_id),
                "scenario": "bad-deployment",
            },
        )
        assert created.status_code == 202
        assert created.json()["state_schema_version"] == 2
        run_id = UUID(created.json()["id"])
        thread_id = created.json()["thread_id"]
        OutboxDispatcher(database, publisher, owner_id="contract-dispatcher").dispatch_once()
        worker = _worker(database, checkpoint_path, clients)
        for message in publisher.messages:
            assert worker.handle(message).processed
        with database.session() as session:
            run = AgentRunRepository(session).require(run_id)
            assert run.status is AgentRunStatus.WAITING_FOR_APPROVAL
            approval = ApprovalRepository(session).get_for_run(run_id)
            hypotheses = HypothesisLineageRepository(session).heads(run_id)
            assert hypotheses and all(item.claim and item.summary for item in hypotheses)
            budget = RunBudgetRepository(session).require(run_id)
            before_counts = (budget.steps_used, budget.llm_calls_used, budget.tool_calls_used)
            assert CheckpointRepository(session).get_for_run(run_id).state_schema_version == 2
    database.engine.dispose()
    reopened = Database(url)
    new_publisher = FakePublisher()
    new_clients = []
    with TestClient(_app(reopened)) as client:
        decision = client.post(
            f"/api/v1/approvals/{approval.id}/approve",
            headers=APPROVER_HEADERS,
            json={"reason": "fictional approval"},
        )
        assert decision.status_code == 200
        OutboxDispatcher(
            reopened, new_publisher, owner_id="contract-resume-dispatcher"
        ).dispatch_once()
        worker = _worker(
            reopened,
            checkpoint_path,
            new_clients,
            config=ModelConfig(timeout_seconds=24, max_retries=1),
        )
        results = [worker.handle(message) for message in new_publisher.messages]
        assert results and all(item.processed for item in results)
        final = client.get(f"/api/v1/runs/{run_id}", headers=ADMIN)
        assert final.status_code == 200 and final.json()["status"] == "SUCCEEDED"
        assert final.json()["thread_id"] == thread_id
        with reopened.session() as session:
            assert ApprovalRepository(session).get_for_run(run_id).status is ApprovalStatus.APPROVED
            assert HypothesisLineageRepository(session).heads(run_id) == hypotheses
            budget = RunBudgetRepository(session).require(run_id)
            assert budget.steps_used >= before_counts[0]
            assert budget.llm_calls_used >= before_counts[1]
            assert budget.tool_calls_used >= before_counts[2]
            assert budget.max_steps == 28
            assert session.query(SimulationReceiptRow).count() == 1
        calls_before = sum(len(item.calls) for item in new_clients)
        for message in new_publisher.messages:
            assert worker.handle(message).reason == "duplicate"
        assert sum(len(item.calls) for item in new_clients) == calls_before
        with reopened.session() as session:
            assert session.query(SimulationReceiptRow).count() == 1
    reopened.engine.dispose()


def _pending(tmp_path, *, schema=2):
    database, simulator, run = _seed(tmp_path)
    if schema != run.state_schema_version:
        run.state_schema_version = schema
        with database.session() as session:
            AgentRunRepository(session).save(run)
    runtime = _runtime(tmp_path, database, simulator)
    try:
        pending = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
    finally:
        runtime.close()
    return database, simulator, pending


def _checkpoint_rows(path):
    with sqlite3.connect(path) as connection:
        return connection.execute(
            "SELECT checkpoint_id,type,checkpoint,metadata FROM checkpoints ORDER BY checkpoint_id"
        ).fetchall()


def _append_fixture_checkpoint(tmp_path, database, simulator, run_id, mutate):
    """Only new disposable fixtures: append a descendant, retain source rows."""
    runtime = _runtime(tmp_path, database, simulator)
    with database.session() as session:
        runtime._run = AgentRunRepository(session).require(run_id)
        runtime._incident = IncidentRepository(session).require(runtime._run.incident_id)
    runtime._acquire_reservation()
    runtime._acquire_lease()
    try:
        runtime.last_graph = runtime.compile()
        runtime.last_config = {"configurable": {"thread_id": runtime._run.thread_id}}
        old = runtime.last_graph.get_state(runtime.last_config)
        original = _checkpoint_rows(tmp_path / "checkpoints.sqlite")
        values = deepcopy(dict(old.values))
        mutate(runtime._run, values)
        config = runtime.last_graph.update_state(runtime.last_config, values)
        with database.session() as session:
            AgentRunRepository(session).save(runtime._run)
            row = CheckpointRepository(session).get_for_run(run_id)
            if row is not None:
                row.checkpoint_id = config["configurable"]["checkpoint_id"]
                row.workflow_name = runtime._run.workflow_name
                row.workflow_version = runtime._run.workflow_version
                row.state_schema_version = runtime._run.state_schema_version
        retained = {row[0]: row for row in _checkpoint_rows(tmp_path / "checkpoints.sqlite")}
        assert all(retained[row[0]] == row for row in original)
    finally:
        runtime._release_lease()
        runtime.close()


@pytest.mark.parametrize(
    "damage,reason",
    [
        ("workflow_version", "unsupported_workflow_version"),
        ("state_version", "unsupported_state_schema"),
        ("legacy_hypothesis", "unsupported_hypothesis_shape"),
        ("counter_text", "invalid_state_shape"),
        ("observation_container", "invalid_observation_shape"),
        ("observation_payload", "observation_lineage_mismatch"),
        ("hypothesis_version", "hypothesis_lineage_mismatch"),
        ("proposal_arguments", "proposal_scope_mismatch"),
        ("environment", "state_identity_mismatch"),
        ("budget_limit", "budget_limits_mismatch"),
    ],
)
def test_matching_headers_do_not_admit_incompatible_checkpoint(
    tmp_path, damage, reason, caplog, monkeypatch
):
    database, simulator, pending = _pending(tmp_path)

    def mutate(run, values):
        if damage == "workflow_version":
            run.workflow_version = CANARY
            values["workflow_version"] = CANARY
        elif damage == "state_version":
            run.state_schema_version = 999
            values["state_schema_version"] = 999
        elif damage == "legacy_hypothesis":
            values["hypotheses"] = [{"summary": CANARY, "confidence": 0.6, "evidence_refs": []}]
        elif damage == "counter_text":
            values["step_count"] = CANARY
        elif damage == "observation_container":
            values["observations"][0]["tool_name"] = {CANARY: True}
        elif damage == "observation_payload":
            values["observations"][0]["payload"]["injected"] = CANARY
        elif damage == "hypothesis_version":
            values["hypotheses"][0]["confidence"] = 0.123
        elif damage == "proposal_arguments":
            values["proposed_action"]["arguments"]["target_version"] = CANARY
        elif damage == "environment":
            values["environment_id"] = str(uuid4())
        elif damage == "budget_limit":
            values["max_llm_calls"] += 1

    _append_fixture_checkpoint(tmp_path, database, simulator, pending.run.id, mutate)
    before_rows = _checkpoint_rows(tmp_path / "checkpoints.sqlite")
    client = FakeLLMClient()
    gateway = ToolGateway(simulator, database=database)
    calls = []
    original_call = gateway.call

    def spy(*args, **kwargs):
        calls.append(True)
        return original_call(*args, **kwargs)

    monkeypatch.setattr(gateway, "call", spy)
    runtime = IncidentTriageRuntime(
        simulator,
        gateway,
        client,
        database=database,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
    )
    try:
        for _ in range(2):
            with pytest.raises(CheckpointCompatibilityError) as rejected:
                runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
            assert str(rejected.value) == f"runtime contract is incompatible: {reason}"
            assert CANARY not in str(rejected.value)
        assert client.calls == [] and calls == []
        assert simulator.mutation_history() == ()
        with database.session() as session:
            events = (
                session.query(AuditEventRow).filter_by(event_type="runtime.contract.rejected").all()
            )
            assert len(events) == 1
            assert events[0].payload_json == {
                "code": "RuntimeContractIncompatible",
                "reason": reason,
            }
            assert CANARY not in json.dumps([row.payload_json for row in events])
            assert session.query(ApprovalDecisionRow).count() == 0
            assert (
                ApprovalRepository(session).get_for_run(pending.run.id).status
                is ApprovalStatus.PENDING
            )
            assert session.query(SimulationReceiptRow).count() == 0
        assert _checkpoint_rows(tmp_path / "checkpoints.sqlite") == before_rows
        assert CANARY not in caplog.text
    finally:
        runtime.close()
        database.engine.dispose()


def test_known_schema_one_with_typed_lineage_is_supported_without_rewrite(tmp_path):
    database, simulator, pending = _pending(tmp_path, schema=1)
    with database.session() as session:
        heads = HypothesisLineageRepository(session).heads(pending.run.id)
    source = _checkpoint_rows(tmp_path / "checkpoints.sqlite")
    runtime = _runtime(tmp_path, database, simulator)
    try:
        result = runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        assert result.run.status is AgentRunStatus.SUCCEEDED
        assert result.run.state_schema_version == 1
        with database.session() as session:
            assert HypothesisLineageRepository(session).heads(pending.run.id) == heads
        assert len(simulator.mutation_history()) == 1
        retained = {row[0]: row for row in _checkpoint_rows(tmp_path / "checkpoints.sqlite")}
        assert all(retained[row[0]] == row for row in source)
    finally:
        runtime.close()
        database.engine.dispose()


class FixtureLoss(BaseException):
    pass


def _running_after_lineage_commit(tmp_path):
    database, simulator, run = _seed(tmp_path)

    def lose(point):
        if point == "after_hypothesis_commit":
            raise FixtureLoss

    runtime = _runtime(tmp_path, database, simulator, fault_injector=lose)
    try:
        with pytest.raises(FixtureLoss):
            runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
    finally:
        runtime.close()
    with database.session() as session:
        assert AgentRunRepository(session).require(run.id).status is AgentRunStatus.RUNNING
        assert CheckpointRepository(session).get_for_run(run.id) is None
        first = HypothesisLineageRepository(session).heads(run.id)[0]
    return database, simulator, run, first


def test_running_current_contract_recovery_before_metadata_keeps_committed_lineage(tmp_path):
    database, simulator, run, first = _running_after_lineage_commit(tmp_path)
    client = FakeLLMClient()
    runtime = _runtime(tmp_path, database, simulator, client=client)
    try:
        pending = runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        assert client.calls[0]["task"] != "hypothesis_update"
        completed = runtime.resume_approval(actor=APPROVER, approved=True, run_id=run.id)
        assert completed.run.status is AgentRunStatus.SUCCEEDED
        with database.session() as session:
            head = HypothesisLineageRepository(session).heads(run.id)[0]
            assert head.id == first.id
            assert (
                session.query(HypothesisVersionRow).filter_by(id=str(first.version_id)).count() == 1
            )
            assert session.query(SimulationReceiptRow).count() == 1
        assert len(simulator.mutation_history()) == 1
    finally:
        runtime.close()
        database.engine.dispose()


def test_running_recovery_rejects_corrupt_shape_without_domain_checkpoint_metadata(tmp_path):
    database, simulator, run, _ = _running_after_lineage_commit(tmp_path)

    def mutate(_run, values):
        values["hypotheses"] = [{"summary": CANARY}]

    _append_fixture_checkpoint(tmp_path, database, simulator, run.id, mutate)
    source = _checkpoint_rows(tmp_path / "checkpoints.sqlite")
    client = FakeLLMClient()
    runtime = _runtime(tmp_path, database, simulator, client=client)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="unsupported_hypothesis_shape"):
            runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert client.calls == [] and simulator.mutation_history() == ()
        assert _checkpoint_rows(tmp_path / "checkpoints.sqlite") == source
        with database.session() as session:
            assert CheckpointRepository(session).get_for_run(run.id) is None
            assert (
                session.query(AuditEventRow)
                .filter_by(event_type="runtime.contract.rejected")
                .count()
                == 1
            )
    finally:
        runtime.close()
        database.engine.dispose()


@pytest.mark.parametrize(
    "field,value", [("workflow_version", CANARY), ("state_schema_version", 77)]
)
def test_queued_unsupported_contract_is_not_bound_or_started(tmp_path, field, value):
    database, simulator, run = _seed(tmp_path)
    setattr(run, field, value)
    with database.session() as session:
        AgentRunRepository(session).save(run)
    client = FakeLLMClient()
    runtime = _runtime(tmp_path, database, simulator, client=client)
    try:
        with pytest.raises(CheckpointCompatibilityError):
            runtime.run_existing(run_id=run.id, environment_id=run.environment_id)
        assert client.calls == [] and simulator.mutation_history() == ()
        with database.session() as session:
            stored = AgentRunRepository(session).require(run.id)
            assert stored.status is AgentRunStatus.QUEUED
            assert stored.model_configuration is None
            assert (
                session.query(AuditEventRow)
                .filter_by(event_type="runtime.contract.rejected")
                .count()
                == 1
            )
    finally:
        runtime.close()
        database.engine.dispose()


@pytest.mark.parametrize("field", ["workflow_name", "workflow_version"])
def test_api_cannot_choose_unimplemented_workflow_contract(tmp_path, field):
    database, _, run = _seed(tmp_path)
    with TestClient(_app(database)) as client:
        response = client.post(
            f"/api/v1/incidents/{run.incident_id}/runs", headers=ADMIN, json={field: CANARY}
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "UnsupportedRuntimeContract"
        assert CANARY not in response.text
        with database.session() as session:
            assert session.query(AgentRunRow).count() == 1
    database.engine.dispose()


def test_compatible_v1_reader_allows_absent_additive_headers_without_mutation(tmp_path):
    from agentops.workflows.incident_triage.state import checkpoint_shape_reason

    database, simulator, pending = _pending(tmp_path, schema=1)
    runtime = _runtime(tmp_path, database, simulator)
    try:
        runtime._hydrate_pending_context(pending.run.id)
        graph = runtime.compile()
        snapshot = graph.get_state({"configurable": {"thread_id": pending.run.thread_id}})
        values = deepcopy(dict(snapshot.values))
        for key in ("workflow_name", "state_schema_version", "hypothesis_ids"):
            values.pop(key)
        values["display_hint"] = "A cosmetic additive field is not execution semantics"
        original = deepcopy(values)
        rows = _checkpoint_rows(tmp_path / "checkpoints.sqlite")
        assert checkpoint_shape_reason(pending.run, values, snapshot.next) is None
        assert values == original
        assert _checkpoint_rows(tmp_path / "checkpoints.sqlite") == rows
    finally:
        runtime.close()
        database.engine.dispose()


def test_contract_admission_does_not_reset_exhausted_durable_tool_budget(tmp_path):
    database, simulator, pending = _pending(tmp_path)
    with database.session() as session:
        budget = RunBudgetRepository(session).require(pending.run.id)
        budget.tool_calls_used = budget.max_tool_calls
    client = FakeLLMClient()
    runtime = _runtime(tmp_path, database, simulator, client=client)
    try:
        result = runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        assert result.run.status is AgentRunStatus.BLOCKED
        assert result.run.last_error_code == "ToolBudgetExceeded"
        assert client.calls == [] and simulator.mutation_history() == ()
        with database.session() as session:
            budget = RunBudgetRepository(session).require(pending.run.id)
            assert budget.tool_calls_used == budget.max_tool_calls
            assert session.query(SimulationReceiptRow).count() == 0
    finally:
        runtime.close()
        database.engine.dispose()


def test_contract_rejection_audit_cannot_write_after_lease_takeover(tmp_path, monkeypatch):
    from datetime import timedelta

    from agentops.domain import utc_now

    database, simulator, pending = _pending(tmp_path)
    now = utc_now()
    client = FakeLLMClient()
    runtime = _runtime(
        tmp_path,
        database,
        simulator,
        client=client,
        lease_owner_id="contract-old-owner",
        lease_clock=lambda: now,
    )
    validate = runtime._validate_runtime_state

    def takeover(snapshot):
        validate(snapshot)
        with database.session() as session:
            RunLeaseRepository(session).acquire(
                pending.run.id,
                owner_id="contract-new-owner",
                now=now + timedelta(seconds=31),
                ttl_seconds=30,
            )
        runtime._reject_runtime_contract("invalid_state_shape")

    monkeypatch.setattr(runtime, "_validate_runtime_state", takeover)
    try:
        with pytest.raises(RunLeaseFencedError):
            runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        assert client.calls == [] and simulator.mutation_history() == ()
        with database.session() as session:
            assert session.query(ApprovalDecisionRow).count() == 0
            assert (
                session.query(AuditEventRow)
                .filter_by(event_type="runtime.contract.rejected")
                .count()
                == 0
            )
    finally:
        runtime.close()
        database.engine.dispose()


def test_runtime_reader_rejects_foreign_thread_even_with_same_state_headers(tmp_path):
    database, simulator, pending = _pending(tmp_path)
    client = FakeLLMClient()
    runtime = _runtime(tmp_path, database, simulator, client=client)
    runtime._hydrate_pending_context(pending.run.id)
    runtime._acquire_reservation()
    runtime._acquire_lease()
    try:
        runtime.last_graph = runtime.compile()
        snapshot = runtime.last_graph.get_state(
            {"configurable": {"thread_id": pending.run.thread_id}}
        )
        foreign = snapshot._replace(config={"configurable": {"thread_id": str(uuid4())}})
        with pytest.raises(CheckpointCompatibilityError, match="checkpoint_thread_mismatch"):
            runtime._validate_runtime_state(foreign)
        assert client.calls == [] and simulator.mutation_history() == ()
    finally:
        runtime._release_lease()
        runtime.close()
        database.engine.dispose()


def test_checkpoint_decode_failure_is_fixed_and_does_not_echo_raw_input(
    tmp_path, monkeypatch, caplog
):
    database, simulator, pending = _pending(tmp_path)
    client = FakeLLMClient()
    runtime = _runtime(tmp_path, database, simulator, client=client)
    compile_graph = runtime.compile

    def compile_with_bad_reader():
        graph = compile_graph()

        def corrupt_reader(_config):
            raise ValueError(CANARY)

        monkeypatch.setattr(graph, "get_state", corrupt_reader)
        return graph

    monkeypatch.setattr(runtime, "compile", compile_with_bad_reader)
    try:
        with pytest.raises(CheckpointCompatibilityError, match="checkpoint_unreadable") as error:
            runtime.resume_approval(actor=APPROVER, approved=True, run_id=pending.run.id)
        assert error.value.__suppress_context__
        assert CANARY not in str(error.value) and CANARY not in caplog.text
        assert client.calls == [] and simulator.mutation_history() == ()
        with database.session() as session:
            event = (
                session.query(AuditEventRow).filter_by(event_type="runtime.contract.rejected").one()
            )
            assert CANARY not in json.dumps(event.payload_json)
            assert session.query(ApprovalDecisionRow).count() == 0
    finally:
        runtime.close()
        database.engine.dispose()


def test_approved_changed_parameters_remain_bound_during_pre_effect_recovery(tmp_path, monkeypatch):
    database, simulator, pending = _pending(tmp_path)
    gateway = ToolGateway(simulator, database=database)
    call = gateway.call

    def stop_before_effect(name, *args, **kwargs):
        if name == "rollback_deployment":
            raise FixtureLoss
        return call(name, *args, **kwargs)

    monkeypatch.setattr(gateway, "call", stop_before_effect)
    runtime = IncidentTriageRuntime(
        simulator,
        gateway,
        database=database,
        checkpoint_path=tmp_path / "checkpoints.sqlite",
    )
    changed = {"service": "payment-service", "target_version": "v1.8.4"}
    try:
        with pytest.raises(FixtureLoss):
            runtime.resume_approval(
                actor=APPROVER, approved=True, approved_parameters=changed, run_id=pending.run.id
            )
    finally:
        runtime.close()
    assert simulator.mutation_history() == ()
    source = _checkpoint_rows(tmp_path / "checkpoints.sqlite")
    recovered = _runtime(tmp_path, database, simulator)
    try:
        result = recovered.resume_approval(
            actor=APPROVER, approved=True, approved_parameters=changed, run_id=pending.run.id
        )
        # The approved current bad version is a no-op; verification must remain
        # honest rather than manufacture a successful remediation.
        assert result.run.status is AgentRunStatus.BLOCKED
        assert result.state["final_outcome"] == "escalated"
        with database.session() as session:
            approval = ApprovalRepository(session).get_for_run(pending.run.id)
            assert approval.approved_parameters == changed
            assert approval.approved_parameter_hash != approval.original_parameter_hash
            assert session.query(ApprovalDecisionRow).count() == 1
            assert session.query(SimulationReceiptRow).count() == 1
        retained = {row[0]: row for row in _checkpoint_rows(tmp_path / "checkpoints.sqlite")}
        assert all(retained[row[0]] == row for row in source)
    finally:
        recovered.close()
        database.engine.dispose()


def test_public_resume_reports_incompatible_shape_without_calls_or_checkpoint_rewrite(
    tmp_path, monkeypatch
):
    database, simulator, pending = _pending(tmp_path)

    def legacy(_run, values):
        values["hypotheses"] = [{"summary": CANARY, "confidence": 0.6}]

    _append_fixture_checkpoint(tmp_path, database, simulator, pending.run.id, legacy)
    source = _checkpoint_rows(tmp_path / "checkpoints.sqlite")
    tool_calls = []
    call = ToolGateway.call

    def spy(self, *args, **kwargs):
        tool_calls.append(True)
        return call(self, *args, **kwargs)

    monkeypatch.setattr(ToolGateway, "call", spy)
    publisher = FakePublisher()
    clients = []
    with TestClient(_app(database)) as client:
        with database.session() as session:
            approval = ApprovalRepository(session).get_for_run(pending.run.id)
        # Existing API records human intent before worker admission; 200 does
        # not assert that a saved checkpoint can execute on this runtime.
        response = client.post(
            f"/api/v1/approvals/{approval.id}/approve",
            headers=APPROVER_HEADERS,
            json={"reason": "fixture approval"},
        )
        assert response.status_code == 200
        OutboxDispatcher(database, publisher, owner_id="refusal-dispatcher").dispatch_once()
        worker = _worker(database, tmp_path / "checkpoints.sqlite", clients)
        results = [worker.handle(message) for message in publisher.messages]
        assert results and all(item.reason == "retry" for item in results)
        assert all(not item.calls for item in clients) and tool_calls == []
        timeline = client.get(f"/api/v1/runs/{pending.run.id}/timeline", headers=ADMIN)
        assert timeline.status_code == 200
        rejected = [
            item for item in timeline.json() if item["event_type"] == "runtime.contract.rejected"
        ]
        assert len(rejected) == 1
        assert rejected[0]["payload"] == {
            "code": "RuntimeContractIncompatible",
            "reason": "unsupported_hypothesis_shape",
        }
        assert CANARY not in timeline.text
        assert CANARY not in client.get(f"/api/v1/runs/{pending.run.id}/state", headers=ADMIN).text
        assert simulator.mutation_history() == ()
        assert _checkpoint_rows(tmp_path / "checkpoints.sqlite") == source
    database.engine.dispose()
