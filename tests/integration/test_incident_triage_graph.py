from pathlib import Path

import pytest

from agentops.domain import AgentRun, AgentRunStatus, Incident, Severity
from agentops.llm import FakeLLMClient, LLMProviderError, ModelConfig, TriageDecision
from agentops.persistence import (
    AgentRunRepository,
    ApprovalRepository,
    Database,
    IncidentRepository,
    ObservationRepository,
)
from agentops.simulator import PersistentSimulator, ScenarioName, Simulator
from agentops.tools import Actor, PermissionDenied, Role, ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime


def test_bad_deployment_graph_investigates_and_stops_at_approval_boundary() -> None:
    simulator = Simulator()
    gateway = ToolGateway(simulator)
    runtime = IncidentTriageRuntime(simulator, gateway, FakeLLMClient(), max_steps=24)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "WAITING_FOR_APPROVAL"
    assert result.state["final_outcome"] == "approval_required"
    assert result.state["proposed_action"]["tool_name"] == "rollback_deployment"
    assert result.state["proposed_action"]["arguments"]["target_version"] == "v1.8.3"
    assert result.state["tool_call_count"] == 4
    assert result.state["step_count"] <= 24
    assert runtime.last_graph is not None
    assert runtime.last_config is not None
    checkpoint = runtime.last_graph.get_state(runtime.last_config)
    assert checkpoint.values["phase"] == "approval"


def test_external_outage_escalates_without_unsafe_side_effect() -> None:
    simulator = Simulator()
    gateway = ToolGateway(simulator)
    runtime = IncidentTriageRuntime(simulator, gateway, max_steps=24)

    result = runtime.run_scenario(ScenarioName.EXTERNAL_DEPENDENCY_OUTAGE)

    assert result.run.status.value == "BLOCKED"
    assert result.state["final_outcome"] == "escalated"
    assert result.state["proposed_action"]["tool_name"] is None
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"


def test_queue_consumer_waits_for_approval_then_restarts_worker_and_verifies() -> None:
    simulator = Simulator()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), max_steps=28)

    pending = runtime.run_scenario(ScenarioName.QUEUE_BACKLOG)
    pending_status = pending.run.status.value
    proposed_tool = pending.state["proposed_action"]["tool_name"]
    diagnostic_tools = [item["tool_name"] for item in pending.state["observations"]]
    result = runtime.resume_approval(
        actor=Actor(actor_id="approver-1", role=Role.APPROVER),
        approved=True,
    )

    assert pending_status == "WAITING_FOR_APPROVAL"
    assert proposed_tool == "restart_worker"
    assert result.run.status.value == "SUCCEEDED"
    assert result.state["final_outcome"] == "resolved"
    assert diagnostic_tools == [
        "get_service_status",
        "query_metrics",
        "search_logs",
        "get_deployment_history",
    ]
    verification = next(
        item["payload"]
        for item in reversed(result.state["observations"])
        if item["tool_name"] == "verify_service"
    )
    assert verification["checks"]["queue_depth_declining"] is True
    assert verification["checks"]["oldest_message_age_declining"] is True


def test_invalid_configuration_collects_config_before_escalating() -> None:
    simulator = Simulator()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), max_steps=28)

    result = runtime.run_scenario(ScenarioName.INVALID_CONFIGURATION)

    assert result.run.status.value == "BLOCKED"
    assert result.state["final_outcome"] == "escalated"
    assert result.state["proposed_action"]["tool_name"] is None
    assert result.state["observations"][-1]["tool_name"] == "get_service_config"
    assert result.state["tool_call_count"] == 5


def test_false_verification_cannot_be_resolved_by_configured_reviewer() -> None:
    simulator = Simulator()
    service = "payment-service"
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {
                    "steps": ["get_service_status"],
                    "reasoning_summary": "Check the affected service before proposing a write",
                }
            ],
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "restart_service",
                    "tool_name": "restart_service",
                    "arguments": {"service": service},
                    "risk_level": 1,
                    "justification": "configured ineffective action for F01 coverage",
                    "evidence_ids": ["get_service_status"],
                }
            ],
            ("review", "ReviewDecision"): [
                {
                    "outcome": "resolved",
                    "verification_summary": "configured reviewer claims success",
                    "remaining_risks": [],
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    resumed = runtime.resume_approval(
        actor=Actor(actor_id="approver-1", role=Role.APPROVER),
        approved=True,
    )

    assert pending.state["final_outcome"] == "approval_required"
    assert resumed.run.status.value == "BLOCKED"
    assert resumed.incident.status.value == "ESCALATED"
    assert resumed.state["final_outcome"] == "escalated"
    verification = next(
        item["payload"]
        for item in reversed(resumed.state["observations"])
        if item["tool_name"] == "verify_service"
    )
    assert verification["healthy"] is False
    assert (
        simulator.query_metrics(service, ["p95_latency_ms"], 60)["metrics"]["p95_latency_ms"]
        == 920.0
    )


def test_restart_service_is_blocked_when_dependency_is_unhealthy() -> None:
    simulator = Simulator()
    service = "order-service"
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {
                    "steps": ["get_service_status"],
                    "reasoning_summary": "Read current service and dependency health",
                }
            ],
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "restart_service",
                    "tool_name": "restart_service",
                    "arguments": {"service": service},
                    "risk_level": 1,
                    "justification": "A generic restart proposal for the applicability guard",
                    "evidence_ids": ["get_service_status"],
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    result = runtime.run_scenario(ScenarioName.INVALID_CONFIGURATION)

    assert result.state["final_outcome"] == "escalated"
    assert result.state["policy_denial_count"] == 1
    assert result.state["proposed_action"]["tool_name"] == "restart_service"
    assert "interrupt_payload" not in result.state
    assert runtime.current_action is None
    assert runtime.current_approval is None
    assert simulator.mutation_history() == ()


def test_explicit_run_id_cannot_resume_another_pending_run() -> None:
    simulator = Simulator()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), max_steps=28)

    first = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    first_run_id = first.run.id
    second = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    with pytest.raises(RuntimeError, match="run_id"):
        runtime.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=first_run_id,
        )

    assert second.state["final_outcome"] == "approval_required"
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"


def test_malformed_triage_output_blocks_run_and_escalates() -> None:
    simulator = Simulator()
    llm = FakeLLMClient(
        configured_responses={
            ("triage", "TriageDecision"): [{}],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.incident.status.value == "ESCALATED"
    assert result.state["final_outcome"] == "tool_error"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert result.state["tool_call_count"] == 0


def test_immediate_escalation_stops_before_diagnostics() -> None:
    simulator = Simulator()
    llm = FakeLLMClient(
        configured_responses={
            ("triage", "TriageDecision"): [
                {
                    "severity_assessment": "SEV1",
                    "summary": "configured urgent escalation",
                    "needs_immediate_escalation": True,
                    "reason": "safety signal requires human handling",
                }
            ]
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.incident.status.value == "ESCALATED"
    assert result.state["final_outcome"] == "escalated"
    assert result.state["tool_call_count"] == 0
    assert result.state["observations"] == []


def test_llm_call_count_matches_provider_attempts() -> None:
    simulator = Simulator()
    llm = FakeLLMClient()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "WAITING_FOR_APPROVAL"
    assert result.state["llm_call_count"] == len(llm.calls)
    assert result.run.llm_call_count == len(llm.calls)


class _RetryOnceLLM:
    def __init__(self) -> None:
        self.calls = 0
        self._fake = FakeLLMClient()

    def generate_structured(self, *, task, messages, response_model, config):
        self.calls += 1
        if self.calls == 1:
            raise LLMProviderError("LLMTimeout", "synthetic timeout")
        return self._fake.generate_structured(
            task=task,
            messages=messages,
            response_model=response_model,
            config=config,
        )


def test_workflow_retries_are_physical_budgeted_attempts() -> None:
    simulator = Simulator()
    llm = _RetryOnceLLM()
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator),
        llm,
        model_config=ModelConfig(max_retries=1),
        max_llm_calls=2,
        retry_sleep=lambda _delay: None,
    )

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.state["last_error_code"] == "LLMBudgetExceeded"
    assert llm.calls == 2
    assert result.state["llm_call_count"] == 2


def test_hypothesis_can_stop_diagnostics_when_more_evidence_is_false() -> None:
    simulator = Simulator()
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {
                    "steps": ["get_service_status", "query_metrics"],
                    "reasoning_summary": "configured two-step plan",
                }
            ],
            ("hypothesis_update", "HypothesisUpdate"): [
                {
                    "hypotheses": [],
                    "needs_more_evidence": False,
                    "recommended_next_focus": "evidence is sufficient",
                }
            ],
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "restart_service",
                    "tool_name": "restart_service",
                    "arguments": {"service": "payment-service"},
                    "risk_level": 1,
                    "justification": "configured bounded write after diagnostics stop",
                    "evidence_ids": ["get_service_status"],
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "WAITING_FOR_APPROVAL"
    assert result.state["tool_call_count"] == 1
    assert [item["tool_name"] for item in result.state["observations"]] == ["get_service_status"]


def test_llm_budget_blocks_before_extra_provider_call() -> None:
    simulator = Simulator()
    llm = FakeLLMClient()
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator),
        llm,
        max_steps=28,
        max_llm_calls=1,
    )

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.state["final_outcome"] == "budget_exceeded"
    assert result.state["last_error_code"] == "LLMBudgetExceeded"
    assert len(llm.calls) == 1
    assert result.state["llm_call_count"] == 1


def test_failed_read_attempt_is_counted() -> None:
    simulator = Simulator()
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {"steps": ["unknown_tool"], "reasoning_summary": "configured invalid plan"}
            ],
            ("tool_selection", "ToolDecision"): [
                {
                    "tool_name": "unknown_tool",
                    "arguments": {"service": "payment-service"},
                    "purpose": "configured invalid call",
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.state["final_outcome"] == "tool_error"
    assert result.state["tool_call_count"] == 1


def test_tool_budget_reserves_verification_before_side_effect() -> None:
    simulator = Simulator()
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator),
        max_steps=28,
        max_tool_calls=6,
    )

    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    resumed = runtime.resume_approval(
        actor=Actor(actor_id="approver-1", role=Role.APPROVER),
        approved=True,
    )

    assert pending.state["final_outcome"] == "approval_required"
    assert resumed.run.status.value == "BLOCKED"
    assert resumed.state["final_outcome"] == "budget_exceeded"
    assert resumed.state["last_error_code"] == "ToolBudgetExceeded"
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"


def test_malformed_review_on_resume_blocks_run_without_leaving_waiting() -> None:
    simulator = Simulator()
    llm = FakeLLMClient(
        configured_responses={
            ("review", "ReviewDecision"): [{}],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    result = runtime.resume_approval(
        actor=Actor(actor_id="approver-1", role=Role.APPROVER),
        approved=True,
    )

    assert pending.state["final_outcome"] == "approval_required"
    assert result.run.status.value == "BLOCKED"
    assert result.state["final_outcome"] == "tool_error"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert result.incident.status.value == "ESCALATED"


def test_active_time_budget_blocks_before_provider_call() -> None:
    class IncrementingClock:
        def __init__(self) -> None:
            self.value = 0.0

        def __call__(self) -> float:
            self.value += 1.0
            return self.value

    simulator = Simulator()
    llm = FakeLLMClient()
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator),
        llm,
        max_steps=28,
        max_active_seconds=0.5,
        clock=IncrementingClock(),
    )

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.state["final_outcome"] == "budget_exceeded"
    assert result.state["last_error_code"] == "TimeBudgetExceeded"
    assert len(llm.calls) == 0


def test_provider_timeout_is_typed_and_blocks_run() -> None:
    class TimeoutClient:
        def __init__(self) -> None:
            self.calls = 0

        def generate_structured(self, **_: object) -> object:
            self.calls += 1
            raise TimeoutError("provider deadline exceeded")

    simulator = Simulator()
    llm = TimeoutClient()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.incident.status.value == "ESCALATED"
    assert result.state["final_outcome"] == "tool_error"
    assert result.state["last_error_code"] == "LLMTimeout"
    assert result.state["tool_call_count"] == 0
    assert llm.calls == 1


def test_provider_error_text_is_not_persisted_in_run_state() -> None:
    secret = "Authorization: Bearer SYNTHETIC-AUDIT-CREDENTIAL"

    class FailingClient:
        def generate_structured(self, **_: object) -> object:
            raise LLMProviderError("LLMAuthentication", secret)

    simulator = Simulator()
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator),
        FailingClient(),
        max_steps=28,
    )

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.run.last_error_code == "LLMAuthentication"
    assert result.run.last_error_message == "LLM provider authentication failed"
    assert secret not in str(result.state)


def test_oversized_structured_output_is_rejected_before_diagnostics() -> None:
    llm = FakeLLMClient(
        configured_responses={
            ("triage", "TriageDecision"): [
                {
                    "severity_assessment": "SEV2",
                    "summary": "x" * 500,
                    "needs_immediate_escalation": False,
                    "reason": "configured oversized output",
                }
            ]
        }
    )
    simulator = Simulator()
    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator),
        llm,
        max_steps=28,
        model_config=ModelConfig(max_output_chars=100),
    )

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.state["final_outcome"] == "tool_error"
    assert result.state["last_error_code"] == "LLMOutputTooLarge"
    assert result.state["tool_call_count"] == 0


def test_step_budget_ends_loop_safely() -> None:
    simulator = Simulator()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), max_steps=3)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.state["final_outcome"] == "step_limit_exceeded"
    assert result.run.status.value == "BLOCKED"
    assert result.state["step_count"] <= 3


def test_fake_llm_is_structured_and_does_not_require_network() -> None:
    client = FakeLLMClient()
    result = client.generate_structured(
        task="triage",
        messages=[],
        response_model=TriageDecision,
        config=ModelConfig(model="fake-deterministic"),
    )
    assert result.output.needs_immediate_escalation is False


def test_approval_resume_executes_exact_action_once_and_persists_decision() -> None:
    simulator = Simulator()
    database = Database("sqlite+pysqlite:///:memory:")
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), database=database)

    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    payload = pending.state["interrupt_payload"]
    assert payload["risk_level"] == "R2"
    assert payload["tool_name"] == "rollback_deployment"
    assert payload["parameters"]["target_version"] == "v1.8.3"

    approver = Actor(actor_id="approver-1", role=Role.APPROVER)
    resumed = runtime.resume_approval(actor=approver, approved=True)

    assert resumed.run.status.value == "SUCCEEDED"
    assert resumed.incident.status.value == "RESOLVED"
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"
    assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1
    with database.session() as session:
        approval = ApprovalRepository(session).require(payload["approval_request_id"])
    assert approval.status.value == "APPROVED"
    assert approval.permits(payload["parameters"])


def test_wrong_role_cannot_resume_and_rejection_has_no_side_effect() -> None:
    simulator = Simulator()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator))
    runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    with pytest.raises(PermissionDenied):
        runtime.resume_approval(
            actor=Actor(actor_id="operator-1", role=Role.OPERATOR),
            approved=True,
        )

    rejected = runtime.resume_approval(
        actor=Actor(actor_id="approver-1", role=Role.APPROVER),
        approved=False,
        reason="rollback window is not approved",
    )
    assert rejected.run.status.value == "BLOCKED"
    assert rejected.state["last_error_code"] == "ApprovalRejected"
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"
    assert simulator.search_logs("payment-service", "rolled back", 20)["entries"] == []


def test_edited_approval_parameters_execute_the_approved_hash() -> None:
    class ApprovalEditSimulator(Simulator):
        def load(self, scenario: ScenarioName | str) -> None:
            super().load(scenario)
            if self.loaded_scenario is ScenarioName.BAD_DEPLOYMENT:
                self._services["payment-service"].deployments.append(
                    {"version": "v1.8.2", "status": "stable"}
                )

    simulator = ApprovalEditSimulator()
    database = Database("sqlite+pysqlite:///:memory:")
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {
                    "steps": ["get_service_status", "get_deployment_history"],
                    "reasoning_summary": "Read current and stable deployment versions",
                }
            ],
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "rollback_deployment",
                    "tool_name": "rollback_deployment",
                    "arguments": {
                        "service": "payment-service",
                        "target_version": "v1.8.3",
                    },
                    "risk_level": 2,
                    "justification": "configured proposal for approval edit coverage",
                    "evidence_ids": ["get_service_status", "get_deployment_history"],
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, database=database)
    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    assert pending.state["proposed_action"]["arguments"]["target_version"] == "v1.8.3"

    resumed = runtime.resume_approval(
        actor=Actor(actor_id="approver-1", role=Role.APPROVER),
        approved=True,
        approved_parameters={"service": "payment-service", "target_version": "v1.8.2"},
    )
    assert resumed.run.status.value == "SUCCEEDED"
    assert resumed.state["proposed_action"]["arguments"]["target_version"] == "v1.8.2"
    assert resumed.state["proposed_action"]["parameter_hash"]
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.2"
    with database.session() as session:
        approval = ApprovalRepository(session).require(
            pending.state["proposed_action"]["approval_request_id"]
        )
    assert approval.status.value == "APPROVED_WITH_CHANGES"
    assert approval.permits(resumed.state["proposed_action"]["arguments"])


def test_duplicate_resume_is_rejected_without_repeating_side_effect() -> None:
    simulator = Simulator()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator))
    runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    approver = Actor(actor_id="approver-1", role=Role.APPROVER)

    runtime.resume_approval(actor=approver, approved=True)
    with pytest.raises(RuntimeError, match="already been decided"):
        runtime.resume_approval(actor=approver, approved=True)

    assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1


def test_runtime_recreation_resumes_from_durable_checkpoint(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'domain.sqlite').as_posix()}")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    runtime1 = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=checkpoint_path,
    )
    pending = runtime1.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    assert pending.run.status.value == "WAITING_FOR_APPROVAL"
    runtime1.close()

    runtime2 = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator, database=database),
        database=database,
        checkpoint_path=checkpoint_path,
    )
    try:
        resumed = runtime2.resume_approval(
            actor=Actor(actor_id="approver-1", role=Role.APPROVER),
            approved=True,
            run_id=pending.run.id,
        )
    finally:
        runtime2.close()

    assert resumed.run.id == pending.run.id
    assert resumed.run.thread_id == pending.run.thread_id
    assert resumed.run.status.value == "SUCCEEDED"
    assert resumed.incident.status.value == "RESOLVED"
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.3"
    assert len(simulator.search_logs("payment-service", "rolled back", 20)["entries"]) == 1


def test_runtime_can_use_persisted_environment_without_loading_it(tmp_path: Path) -> None:
    database = Database(
        f"sqlite+pysqlite:///{(tmp_path / 'runtime-environment.sqlite').as_posix()}"
    )
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    gateway = ToolGateway(simulator)
    runtime = IncidentTriageRuntime(simulator, gateway, database=database, max_steps=24)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "WAITING_FOR_APPROVAL"
    assert result.state["environment_id"] == str(simulator.environment_identity.environment_id)
    assert result.state["final_outcome"] == "approval_required"


def test_persistent_run_existing_honors_cancel_intent_before_start() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    incident = Incident(
        title="cancel before start",
        description="durable cancellation fence",
        service_name="payment-service",
        severity=Severity.SEV2,
        created_by="test",
    )
    run = AgentRun(
        incident_id=incident.id,
        environment_id=simulator.environment_identity.environment_id,
    )
    run.transition_to(AgentRunStatus.QUEUED)
    run.request_cancel()
    with database.session() as session:
        IncidentRepository(session).save(incident)
        AgentRunRepository(session).save(run)

    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), database=database)
    try:
        result = runtime.run_existing(
            run_id=run.id,
            environment_id=simulator.environment_identity.environment_id,
            scenario=ScenarioName.BAD_DEPLOYMENT,
        )
    finally:
        runtime.close()

    assert result.run.status is AgentRunStatus.CANCELLED
    assert result.state["final_outcome"] == "cancelled"
    assert simulator.get_service_status("payment-service")["version"] == "v1.8.4"
    with database.session() as session:
        persisted = AgentRunRepository(session).require(run.id)
        assert persisted.status is AgentRunStatus.CANCELLED
        assert persisted.cancel_requested_at is not None


def test_persistent_resume_cancel_intent_fences_approval_effect() -> None:
    database = Database("sqlite+pysqlite:///:memory:")
    database.create_schema()
    simulator = PersistentSimulator.create(database, ScenarioName.BAD_DEPLOYMENT)
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), database=database)

    pending = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)
    assert pending.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
    before_version = simulator.environment_identity.version
    with database.session() as session:
        persisted = AgentRunRepository(session).require(pending.run.id)
        persisted.request_cancel()
        AgentRunRepository(session).save(persisted)

    resumed = runtime.resume_approval(
        actor=Actor(actor_id="approver-1", role=Role.APPROVER),
        approved=True,
        run_id=pending.run.id,
    )
    runtime.close()

    assert resumed.run.status is AgentRunStatus.CANCELLED
    assert resumed.state["final_outcome"] == "cancelled"
    assert simulator.environment_identity.version == before_version
    with database.session() as session:
        approval = ApprovalRepository(session).get_for_run(pending.run.id)
        assert approval is not None
        assert approval.status.value == "PENDING"


def test_database_runtime_persists_observations_without_ground_truth(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'observations.sqlite').as_posix()}")
    database.create_schema()
    simulator = Simulator()
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), database=database)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    with database.session() as session:
        rows = ObservationRepository(session).list_for_run(result.run.id)

    assert len(rows) == len(result.state["observations"])
    assert [row.sequence for row in rows] == list(range(len(rows)))
    assert all(
        row.environment_id == str(simulator.environment_identity.environment_id) for row in rows
    )
    assert all("root_cause" not in row.payload_json for row in rows)
    assert all("expected_action" not in row.payload_json for row in rows)


def test_runtime_can_skip_schema_creation_for_migration_managed_database(tmp_path: Path) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'managed-schema.sqlite').as_posix()}")
    database.create_schema()

    def fail_create_schema() -> None:
        raise AssertionError("managed runtime must not create schema")

    database.create_schema = fail_create_schema  # type: ignore[method-assign]
    simulator = Simulator()

    runtime = IncidentTriageRuntime(
        simulator,
        ToolGateway(simulator),
        database=database,
        auto_create_schema=False,
    )

    assert runtime.database is database


def test_semantic_remediation_rejects_foreign_evidence_before_approval() -> None:
    simulator = Simulator()
    llm = FakeLLMClient(
        configured_responses={
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "rollback_deployment",
                    "tool_name": "rollback_deployment",
                    "arguments": {
                        "service": "payment-service",
                        "target_version": "v1.8.3",
                    },
                    "risk_level": 2,
                    "justification": "proposal with an evidence reference from another run",
                    "evidence_ids": ["foreign-run-observation"],
                }
            ]
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm, max_steps=28)

    result = runtime.run_scenario(ScenarioName.BAD_DEPLOYMENT)

    assert result.run.status.value == "BLOCKED"
    assert result.state["final_outcome"] == "escalated"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert "interrupt_payload" not in result.state
