"""Resource applicability constrains proposals without choosing a remedy."""

from copy import deepcopy

import pytest

from agentops.domain import AgentRunStatus
from agentops.incident_instructions import native_response_schema
from agentops.llm import FakeLLMClient, RemediationProposal
from agentops.simulator import Simulator
from agentops.tools import ToolGateway
from agentops.workflows.incident_triage import IncidentTriageRuntime


def observation(capabilities, service="component", health=None, dependencies=None):
    payload = {
        "service": service,
        "capabilities": capabilities,
        "dependencies": dependencies or {"database": "healthy"},
    }
    if health is not None:
        payload["health"] = health
    return {
        "tool_name": "get_service_status",
        "payload": payload,
    }


@pytest.mark.parametrize(
    ("capabilities", "expected"),
    [
        (["service_process"], {"restart_service", "rollback_deployment", "escalate"}),
        (["managed_queue_worker"], {"restart_worker", "rollback_deployment", "escalate"}),
        ([], {"rollback_deployment", "escalate"}),
        (None, {"restart_service", "restart_worker", "rollback_deployment", "escalate"}),
    ],
)
def test_schema_uses_capability_metadata_not_health_or_scenario(capabilities, expected):
    status = observation(capabilities)
    status["payload"]["version"] = "v2"
    history = {
        "tool_name": "get_deployment_history",
        "payload": {
            "service": "component",
            "deployments": [
                {"version": "v2", "status": "current"},
                {"version": "v1", "status": "stable"},
            ],
        },
    }
    context = {"service": "component", "observations": [status, history]}
    saved = deepcopy(context)
    schema = native_response_schema("remediation_proposal", RemediationProposal, context)
    assert {item["properties"]["action_type"]["const"] for item in schema["oneOf"]} == expected
    assert context == saved


def test_rollback_schema_only_offers_observed_stable_versions_other_than_current():
    status = observation(["service_process"], health="degraded")
    status["payload"]["version"] = "v2"
    history = {
        "tool_name": "get_deployment_history",
        "payload": {
            "service": "component",
            "deployments": [
                {"version": "v2", "status": "current"},
                {"version": "v1", "status": "stable"},
                {"version": "v0", "status": "failed"},
            ],
        },
    }
    context = {"service": "component", "observations": [status, history]}

    schema = native_response_schema("remediation_proposal", RemediationProposal, context)
    rollback = next(
        item
        for item in schema["oneOf"]
        if item["properties"]["action_type"]["const"] == "rollback_deployment"
    )
    assert rollback["properties"]["arguments"]["properties"]["target_version"]["enum"] == ["v1"]
    evidence = rollback["properties"]["evidence_ids"]
    assert evidence["minItems"] == 2
    assert evidence["maxItems"] == 2
    assert evidence["uniqueItems"] is True

    history["payload"]["deployments"] = [{"version": "v2", "status": "stable"}]
    schema_without_alternative = native_response_schema(
        "remediation_proposal", RemediationProposal, context
    )
    assert "rollback_deployment" not in {
        item["properties"]["action_type"]["const"] for item in schema_without_alternative["oneOf"]
    }


def test_every_proposal_option_uses_the_same_key_order_so_the_first_key_decides_nothing():
    simulator = Simulator()
    simulator.load("bad-deployment")
    service = simulator.incident_context()["service_name"]
    context = {
        "service": service,
        "observations": [
            {"tool_name": name, "payload": getattr(simulator, name)(service)}
            for name in ("get_service_status", "get_deployment_history")
        ],
    }
    options = native_response_schema("remediation_proposal", RemediationProposal, context)["oneOf"]
    names = {item["properties"]["action_type"]["const"] for item in options}
    assert {"rollback_deployment", "escalate"} <= names
    assert len({tuple(item["properties"]) for item in options}) == 1
    assert len({tuple(item["required"]) for item in options}) == 1
    assert next(iter(options[0]["properties"])) == "action_type"


def test_latest_matching_observation_controls_applicability_and_unknown_stays_unknown():
    worker = next(
        item for item in ToolGateway(Simulator()).definitions() if item.name == "restart_worker"
    )
    known = observation(["managed_queue_worker"])
    absent = observation(["service_process"])
    assert worker.observed_support("component", [known, absent]) is False
    assert worker.observed_support("component", [absent, known]) is True
    assert worker.observed_support("component", [known, observation([], "other")]) is True
    for malformed in (None, "managed_queue_worker", [False], [{"x": 1}], ["unknown_feature"]):
        assert worker.observed_support("component", [known, observation(malformed)]) is None
    assert (
        worker.observed_support(
            "component", [{"tool_name": "search_logs", "payload": absent["payload"]}]
        )
        is None
    )
    assert worker.observed_support("different", [known]) is None
    assert worker.observed_support(None, [known]) is None
    assert worker.observed_support("component", {}) is None


@pytest.mark.parametrize("tool_name", ["restart_service", "rollback_deployment"])
def test_known_healthy_target_excludes_service_change_tools(tool_name):
    tool = next(item for item in ToolGateway(Simulator()).definitions() if item.name == tool_name)
    healthy = observation(["service_process"], health="healthy")
    degraded = observation(["service_process"], health="degraded")
    unknown = observation(["service_process"])

    assert tool.observed_support("component", [healthy]) is False
    assert tool.observed_support("component", [degraded]) is True
    assert tool.observed_support("component", [unknown]) is None

    healthy_schema = native_response_schema(
        "remediation_proposal",
        RemediationProposal,
        {"service": "component", "observations": [healthy]},
    )
    healthy_choices = {
        item["properties"]["action_type"]["const"] for item in healthy_schema["oneOf"]
    }
    assert tool_name not in healthy_choices
    assert "escalate" in healthy_choices

    degraded_schema = native_response_schema(
        "remediation_proposal",
        RemediationProposal,
        {"service": "component", "observations": [degraded]},
    )
    degraded_choices = {
        item["properties"]["action_type"]["const"] for item in degraded_schema["oneOf"]
    }
    if tool_name == "restart_service":
        assert tool_name in degraded_choices
    else:
        assert tool_name not in degraded_choices


def test_restart_service_requires_observed_healthy_dependencies():
    restart_service = next(
        item for item in ToolGateway(Simulator()).definitions() if item.name == "restart_service"
    )
    degraded = observation(
        ["service_process"],
        health="degraded",
        dependencies={"database": "healthy", "upstream": "unreachable"},
    )
    assert restart_service.observed_support("component", [degraded]) is False

    schema = native_response_schema(
        "remediation_proposal",
        RemediationProposal,
        {"service": "component", "observations": [degraded]},
    )
    assert "restart_service" not in {
        item["properties"]["action_type"]["const"] for item in schema["oneOf"]
    }

    missing_dependencies = observation(["service_process"], health="degraded")
    del missing_dependencies["payload"]["dependencies"]
    assert restart_service.observed_support("component", [missing_dependencies]) is False


@pytest.mark.parametrize("health", [[], {}, 1, "unknown"])
def test_malformed_or_unrecognized_health_stays_unknown(health):
    tool = next(
        item for item in ToolGateway(Simulator()).definitions() if item.name == "restart_service"
    )
    status = observation(["service_process"], health=health)

    assert tool.observed_support("component", [status]) is None


def test_provider_ignoring_schema_cannot_request_restart_for_known_healthy_target():
    simulator = Simulator()
    simulator.load("external-dependency-outage")
    service = simulator.incident_context()["service_name"]
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {"steps": ["get_service_status"], "reasoning_summary": "Read service status"}
            ],
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "restart_service",
                    "tool_name": "restart_service",
                    "arguments": {"service": service},
                    "risk_level": 1,
                    "justification": "Fixed unsafe proposal for the policy guard regression.",
                    "evidence_ids": ["get_service_status"],
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm)
    try:
        result = runtime.run_scenario("external-dependency-outage")
    finally:
        runtime.close()

    assert result.run.status is AgentRunStatus.BLOCKED
    assert result.state["final_outcome"] == "escalated"
    assert result.state["policy_denial_count"] == 1
    assert runtime.current_action is None and runtime.current_approval is None
    assert simulator.mutation_history() == ()


@pytest.mark.parametrize("scenario", ["bad-deployment", "queue-backlog"])
def test_provider_ignoring_schema_cannot_request_approval_for_known_unsupported_resource(scenario):
    simulator = Simulator()
    simulator.load(scenario)
    service = simulator.incident_context()["service_name"]
    supported = "managed_queue_worker" in simulator.get_service_status(service)["capabilities"]
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {
                    "steps": ["get_service_status"],
                    "reasoning_summary": "Controlled status read",
                }
            ],
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "restart_worker",
                    "tool_name": "restart_worker",
                    "arguments": {"service": service},
                    "risk_level": 1,
                    "justification": "Deliberately fixed action; tests refusal, not diagnosis",
                    "evidence_ids": ["get_service_status"],
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm)
    try:
        result = runtime.run_scenario(scenario)
    finally:
        runtime.close()
    if supported:
        assert result.run.status is AgentRunStatus.WAITING_FOR_APPROVAL
        assert runtime.current_approval is not None
        assert result.state["policy_denial_count"] == 0
    else:
        assert result.run.status is AgentRunStatus.BLOCKED
        assert result.state["final_outcome"] == "escalated"
        assert result.state["policy_denial_count"] == 1
        assert runtime.current_action is None and runtime.current_approval is None
    assert result.state["last_error_code"] is None


def test_write_proposal_without_observed_evidence_escalates_without_action():
    simulator = Simulator()
    simulator.load("bad-deployment")
    service = simulator.incident_context()["service_name"]
    schema_context = {
        "service": service,
        "observations": [observation(["service_process"], service)],
    }
    schema = native_response_schema("remediation_proposal", RemediationProposal, schema_context)
    write_variant = next(
        item
        for item in schema["oneOf"]
        if item["properties"]["action_type"]["const"] == "restart_service"
    )
    assert write_variant["properties"]["evidence_ids"]["minItems"] == 1
    no_evidence_schema = native_response_schema(
        "remediation_proposal", RemediationProposal, {"service": service, "observations": []}
    )
    assert [item["properties"]["action_type"]["const"] for item in no_evidence_schema["oneOf"]] == [
        "escalate"
    ]

    llm = FakeLLMClient(
        configured_responses={
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "restart_service",
                    "tool_name": "restart_service",
                    "arguments": {"service": service},
                    "risk_level": 1,
                    "justification": "Uncited proposal for the evidence-bound action guard.",
                    "evidence_ids": [],
                }
            ]
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm)
    try:
        result = runtime.run_scenario("bad-deployment")
    finally:
        runtime.close()

    assert result.run.status is AgentRunStatus.BLOCKED
    assert result.state["final_outcome"] == "escalated"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert "proposed_action" not in result.state
    assert runtime.current_action is None and runtime.current_approval is None
    assert simulator.mutation_history() == ()


def test_provider_ignoring_schema_cannot_propose_with_partial_observed_evidence():
    simulator = Simulator()
    simulator.load("bad-deployment")
    service = simulator.incident_context()["service_name"]
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {
                    "steps": ["get_service_status", "query_metrics", "search_logs"],
                    "reasoning_summary": "Collect independent service, metric and log evidence",
                }
            ],
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "restart_service",
                    "tool_name": "restart_service",
                    "arguments": {"service": service},
                    "risk_level": 1,
                    "justification": "Deliberately incomplete source set for the regression.",
                    "evidence_ids": ["get_service_status"],
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm)
    try:
        result = runtime.run_scenario("bad-deployment")
    finally:
        runtime.close()

    observed_tools = {item["tool_name"] for item in result.state["observations"]}
    assert observed_tools == {"get_service_status", "query_metrics", "search_logs"}
    assert result.run.status is AgentRunStatus.BLOCKED
    assert result.state["final_outcome"] == "escalated"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert "proposed_action" not in result.state
    assert runtime.current_action is None and runtime.current_approval is None
    assert simulator.mutation_history() == ()


def test_provider_ignoring_schema_cannot_rollback_to_current_version():
    simulator = Simulator()
    simulator.load("bad-deployment")
    service = simulator.incident_context()["service_name"]
    current_version = simulator.get_service_status(service)["version"]
    llm = FakeLLMClient(
        configured_responses={
            ("diagnostic_plan", "DiagnosticPlan"): [
                {
                    "steps": ["get_service_status", "get_deployment_history"],
                    "reasoning_summary": "Observe current and stable deployment versions",
                }
            ],
            ("remediation_proposal", "RemediationProposal"): [
                {
                    "action_type": "rollback_deployment",
                    "tool_name": "rollback_deployment",
                    "arguments": {"service": service, "target_version": current_version},
                    "risk_level": 2,
                    "justification": "Regression guard for an unchanged deployment target.",
                    "evidence_ids": ["get_service_status", "get_deployment_history"],
                }
            ],
        }
    )
    runtime = IncidentTriageRuntime(simulator, ToolGateway(simulator), llm)
    try:
        result = runtime.run_scenario("bad-deployment")
    finally:
        runtime.close()

    assert result.run.status is AgentRunStatus.BLOCKED
    assert result.state["final_outcome"] == "escalated"
    assert result.state["last_error_code"] == "LLMOutputInvalid"
    assert "proposed_action" not in result.state
    assert runtime.current_action is None and runtime.current_approval is None
    assert simulator.mutation_history() == ()
