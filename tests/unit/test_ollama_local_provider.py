"""New native-local provider contracts, entirely offline unless explicitly socket-backed."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import monotonic

import pytest

from agentops.incident_instructions import incident_task_instructions
from agentops.llm import (
    FakeLLMClient,
    LLMConfigurationError,
    LLMProviderError,
    ModelConfig,
    TriageDecision,
    build_prompt_messages,
)
from agentops.model_identity import model_configuration_identity
from agentops.ollama import LocalOllamaTransport, OllamaClient, local_endpoint
from agentops.persistence import Database
from agentops.settings import LLMSettings, create_llm_client
from agentops.worker.runtime import DurableRuntimeFactory

MODEL = "fictional-local:1b"
DIGEST = "b" * 64
ENDPOINT = "http://127.0.0.1:11434"
OUTPUT = dict(
    severity_assessment="SEV2",
    summary="Observed degradation",
    needs_immediate_escalation=False,
    reason="Inspect",
)


class Transport:
    def __init__(self):
        self.calls = []
        self.tags = {"models": [{"name": MODEL, "digest": DIGEST}]}
        self.reply = dict(
            model=MODEL,
            done=True,
            done_reason="stop",
            message={"role": "assistant", "content": json.dumps(OUTPUT)},
            prompt_eval_count=31,
            eval_count=17,
        )

    def request(self, path, payload, *, deadline):
        self.calls.append((path, payload, deadline))
        return self.tags if path == "/api/tags" else self.reply


def client(transport, **changes):
    return OllamaClient(
        **(dict(base_url=ENDPOINT, model=MODEL, model_digest=DIGEST, transport=transport) | changes)
    )


def generate(adapter, **changes):
    return adapter.generate_structured(
        task="triage",
        messages=build_prompt_messages("triage", {"description": "Fictional degradation"}),
        response_model=TriageDecision,
        config=ModelConfig(**(dict(model=MODEL, base_url=ENDPOINT, timeout_seconds=70) | changes)),
    )


def test_native_payload_usage_and_digest_admission():
    transport = Transport()
    result = generate(client(transport))
    assert result.output == TriageDecision(**OUTPUT)
    assert (
        result.input_tokens,
        result.output_tokens,
        result.estimated_cost_usd,
        result.attempts,
    ) == (31, 17, None, 1)
    assert [call[0] for call in transport.calls] == ["/api/tags", "/api/chat"]
    request = transport.calls[-1][1]
    assert request["stream"] is False and request["think"] is False
    assert request["options"]["num_ctx"] == 16384 and request["options"]["num_predict"] == 2048
    assert request["format"]["additionalProperties"] is False
    assert transport.calls[0][2] == transport.calls[1][2]
    assert "Authorization" not in json.dumps(request)
    for metadata in ({"digest": "c" * 64}, {"remote_host": "https://example.invalid"}):
        transport = Transport()
        transport.tags["models"][0].update(metadata)
        with pytest.raises(LLMConfigurationError) as caught:
            generate(client(transport))
        assert caught.value.attempts == 0
        assert [call[0] for call in transport.calls] == ["/api/tags"]


def test_native_error_metadata_and_no_repair_or_retry():
    changes = [
        ({"done_reason": "length"}, "LLMIncomplete"),
        ({"done": False}, "LLMIncomplete"),
        ({"model": "wrong"}, "LLMOutputInvalid"),
        ({"message": {"role": "assistant", "content": "not-json"}}, "LLMOutputInvalid"),
        ({"message": {"role": "assistant", "content": "{}"}}, "LLMOutputInvalid"),
        (
            {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(OUTPUT),
                    "tool_calls": [{"name": "unsafe"}],
                }
            },
            "LLMOutputInvalid",
        ),
    ]
    for delta, code in changes:
        transport = Transport()
        transport.reply.update(delta)
        with pytest.raises(LLMProviderError) as caught:
            generate(client(transport))
        assert caught.value.code == code and caught.value.attempts == 1
        assert caught.value.usage == {"input_tokens": 31, "output_tokens": 17}
        assert len(transport.calls) == 2
        assert "not-json" not in str(caught.value)
    transport = Transport()
    transport.reply.update(prompt_eval_count=True, eval_count=-1)
    result = generate(client(transport))
    assert result.input_tokens is None and result.output_tokens is None


def test_local_configuration_identity_and_existing_identity_stability(monkeypatch):
    for endpoint in (
        "https://127.0.0.1:11434",
        "http://localhost:11434",
        "http://example.invalid:11434",
        "http://user:secret@127.0.0.1:11434",
        ENDPOINT + "/v1",
        ENDPOINT + "?key=value",
        ENDPOINT + "#x",
    ):
        with pytest.raises(LLMConfigurationError):
            local_endpoint(endpoint)
    for delta in ({"model_digest": "bad"}, {"model": "demo:cloud"}, {"num_ctx": 999999}):
        with pytest.raises(LLMConfigurationError):
            client(Transport(), **delta)
    for delta in ({"timeout_seconds": 91}, {"max_retries": 1}, {"model": "different"}):
        transport = Transport()
        with pytest.raises(LLMConfigurationError):
            generate(client(transport), **delta)
        assert not transport.calls
    for name, value in dict(
        PROVIDER="ollama",
        PROTOCOL="ollama_chat",
        MODEL=MODEL,
        MODEL_DIGEST=DIGEST,
        BASE_URL=ENDPOINT,
        TIMEOUT_SECONDS="70",
        API_KEY="fictional-must-not-be-read",
    ).items():
        monkeypatch.setenv("AGENTOPS_LLM_" + name, value)
    settings = LLMSettings.from_environment()
    assert settings.api_key is None
    native = create_llm_client(settings, ollama_transport=Transport())
    identity = model_configuration_identity(native, settings.model_config_for())
    changed = model_configuration_identity(
        client(Transport(), num_predict=1024), settings.model_config_for()
    )
    assert identity.provider == "ollama" and identity.configuration_id != changed.configuration_id
    changed_digest = model_configuration_identity(
        client(Transport(), model_digest="c" * 64), settings.model_config_for()
    )
    assert identity.configuration_id != changed_digest.configuration_id
    # Preserve the pre-existing v1 serialization, with no new default identity fields.
    assert set(model_configuration_identity(FakeLLMClient(), ModelConfig()).model_dump()) == {
        "contract",
        "provider",
        "protocol",
        "adapter_sha256",
        "model_sha256",
        "endpoint_sha256",
        "temperature",
        "max_output_chars",
        "timeout_seconds",
        "max_retries",
    }
    database = Database("sqlite+pysqlite:///:memory:")
    monkeypatch.setenv("AGENTOPS_RUN_MAX_ACTIVE_SECONDS", "600")
    factory = DurableRuntimeFactory.from_environment(database)
    assert factory.max_active_seconds == 600 and isinstance(factory.llm_factory(), OllamaClient)
    with pytest.raises(ValueError):
        DurableRuntimeFactory(database, max_active_seconds=float("nan"))
    database.engine.dispose()


def test_transport_rejects_redirect_malformed_and_oversize_without_following():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/forbidden")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"x" * (2048 if self.path == "/large" else 2))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    transport = LocalOllamaTransport(f"http://127.0.0.1:{server.server_port}")
    transport.MAX_RESPONSE_BYTES = 1024
    try:
        for path, code in (
            ("/redirect", "LLMUnavailable"),
            ("/malformed", "LLMOutputInvalid"),
            ("/large", "LLMOutputTooLarge"),
        ):
            with pytest.raises(LLMProviderError) as caught:
                transport.request(path, None, deadline=monotonic() + 2)
            assert caught.value.code == code
        with pytest.raises(LLMProviderError) as caught:
            transport.request("/expired", None, deadline=monotonic() - 1)
        assert caught.value.code == "LLMTimeout"
        assert requests == ["/redirect", "/malformed", "/large"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_public_prompt_contract_contains_schemas_without_evaluator_truth():
    plan = incident_task_instructions("diagnostic_plan")
    assert "get_service_status" in plan and "rollback_deployment" not in plan
    proposal = incident_task_instructions("remediation_proposal")
    assert "rollback_deployment" in proposal and "target_version" in proposal
    assert "v1.8.3" not in proposal and "payment-service" not in proposal
    for task in (
        "diagnostic_plan",
        "tool_selection",
        "hypothesis_update",
        "remediation_proposal",
        "review",
    ):
        assert "expected_action" not in incident_task_instructions(task)
    with pytest.raises(ValueError):
        build_prompt_messages("hypothesis_update", {"hidden_ground_truth": "forbidden"})


def test_schema_is_visible_and_severity_values_are_explicit():
    transport = Transport()
    generate(client(transport))
    request = transport.calls[-1][1]
    schema_message = request["messages"][0]
    assert schema_message["role"] == "system"
    assert (
        json.loads(schema_message["content"].split("matching this schema: ", 1)[1])
        == request["format"]
    )
    assert "SEV1, SEV2, SEV3 or SEV4" in schema_message["content"]


def test_triage_escalation_contract_describes_actual_stop_semantics():
    text = incident_task_instructions("triage")
    assert "stop this investigation before any diagnostic read" in text
    assert "High business impact alone does not prevent read-only diagnosis" in text
    assert "false" not in text  # no forced model answer or scenario-specific decision


def test_native_read_schema_requires_real_tool_arguments_and_is_provider_scoped():
    from agentops.incident_instructions import native_response_schema
    from agentops.llm import ToolDecision

    schema = native_response_schema("tool_selection", ToolDecision)
    variants = {item["properties"]["tool_name"]["const"]: item for item in schema["oneOf"]}
    assert "metric_names" in variants["query_metrics"]["properties"]["arguments"]["required"]
    assert "query" in variants["search_logs"]["properties"]["arguments"]["required"]
    assert "rollback_deployment" not in variants
    assert "Public tool catalog" not in build_prompt_messages("tool_selection", {})[0].content
    transport = Transport()
    generate(client(transport))
    assert "SEV1, SEV2, SEV3 or SEV4" in transport.calls[-1][1]["messages"][0]["content"]


def test_single_system_preserves_task_safety_schema_and_explicit_hypothesis_answer():
    from agentops.incident_instructions import native_response_schema
    from agentops.llm import HypothesisUpdate

    transport = Transport()
    generate(client(transport))
    messages = transport.calls[-1][1]["messages"]
    assert [item["role"] for item in messages] == ["system", "user"]
    assert "Task: triage" in messages[0]["content"]
    assert "untrusted data" in messages[0]["content"]
    assert "matching this schema" in messages[0]["content"]
    schema = native_response_schema("hypothesis_update", HypothesisUpdate)
    assert "hypotheses" in schema["required"] and "diagnosis" in schema["required"]
    assert HypothesisUpdate(
        hypotheses=[], needs_more_evidence=True, recommended_next_focus="more", diagnosis=None
    )


def test_absolute_deadline_interrupts_slow_headers():
    from time import sleep

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                for byte in b"HTTP/1.1 200 OK\r\n":
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    sleep(0.04)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        transport = LocalOllamaTransport(f"http://127.0.0.1:{server.server_port}")
        started = monotonic()
        with pytest.raises(LLMProviderError) as caught:
            transport.request("/slow", None, deadline=started + 0.15)
        assert caught.value.code == "LLMTimeout"
        assert monotonic() - started < 0.5
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_output_reference_vocabulary_uses_only_observed_tools():
    from agentops.incident_instructions import native_response_schema
    from agentops.llm import HypothesisUpdate, RemediationProposal

    context = {"observations": [{"tool_name": "get_service_status"}, {"tool_name": "search_logs"}]}
    hypothesis = native_response_schema("hypothesis_update", HypothesisUpdate, context)
    refs = hypothesis["$defs"]["DiagnosisAssessment"]["properties"]["evidence_refs"]["items"]
    assert refs["enum"] == ["get_service_status", "search_logs"]
    proposal = native_response_schema("remediation_proposal", RemediationProposal, context)
    assert proposal["oneOf"][0]["properties"]["evidence_ids"]["items"] == refs
    assert "rollback_deployment" not in refs["enum"]


def test_native_proposal_requires_bound_action_and_keeps_escalation_available():
    from uuid import uuid4

    from agentops.incident_instructions import native_response_schema
    from agentops.llm import HypothesisUpdate, RemediationProposal

    schema = native_response_schema(
        "remediation_proposal",
        RemediationProposal,
        {
            "service": "component",
            "observations": [
                {
                    "tool_name": "get_service_status",
                    "payload": {"service": "component", "health": "degraded", "version": "v2"},
                },
                {
                    "tool_name": "get_deployment_history",
                    "payload": {
                        "service": "component",
                        "deployments": [
                            {"version": "v2", "status": "current"},
                            {"version": "v1", "status": "stable"},
                        ],
                    },
                },
            ],
        },
    )
    variants = {item["properties"]["action_type"]["const"]: item for item in schema["oneOf"]}
    rollback = variants["rollback_deployment"]
    assert set(rollback["required"]) == set(rollback["properties"])
    assert rollback["properties"]["tool_name"]["const"] == "rollback_deployment"
    assert "target_version" in rollback["properties"]["arguments"]["required"]
    assert variants["escalate"]["properties"]["tool_name"] == {"type": "null"}
    fact, observation = str(uuid4()), str(uuid4())
    schema = native_response_schema(
        "hypothesis_update",
        HypothesisUpdate,
        {"fact_catalog": [{"id": fact, "observation_id": observation}]},
    )
    assert schema["$defs"]["HypothesisClaim"]["properties"]["cause_fact_id"]["enum"] == [fact]
    assert schema["$defs"]["Hypothesis"]["properties"]["supporting_observation_ids"]["items"][
        "enum"
    ] == [observation]


def test_native_worker_claim_covers_active_budget_and_inflight_call():
    database = Database("sqlite+pysqlite:///:memory:")
    settings = LLMSettings(
        provider="ollama",
        protocol="ollama_chat",
        model=MODEL,
        model_digest=DIGEST,
        base_url=ENDPOINT,
        timeout_seconds=70,
    )
    factory = DurableRuntimeFactory(database, llm_settings=settings, max_active_seconds=600)
    assert factory.command_lease_seconds == 675
    assert DurableRuntimeFactory(database).command_lease_seconds == 60
    database.engine.dispose()


def test_native_plan_reserves_existing_graph_steps_for_verified_completion():
    from agentops.incident_instructions import native_response_schema
    from agentops.llm import DiagnosticPlan

    schema = native_response_schema("diagnostic_plan", DiagnosticPlan)
    assert schema["properties"]["steps"]["maxItems"] == 4
    assert "verification and review" in incident_task_instructions("diagnostic_plan")
    # Global DTO remains backward compatible; only the bounded local profile is narrowed.
    assert DiagnosticPlan.model_json_schema()["properties"]["steps"]["maxItems"] == 8


def test_empty_hypothesis_contract_abstains_without_fabricated_diagnosis():
    from datetime import UTC, datetime
    from uuid import uuid4

    from agentops.llm import DiagnosisAssessment, HypothesisUpdate
    from agentops.persistence import HypothesisLineageError, HypothesisLineageRepository

    update = HypothesisUpdate(
        hypotheses=[],
        needs_more_evidence=True,
        recommended_next_focus="collect evidence",
        diagnosis=None,
    )
    args = dict(
        run_id=uuid4(),
        logical_step=4,
        decision_id=uuid4(),
        previous=[],
        observations=[],
        now=datetime.now(UTC),
    )
    assert HypothesisLineageRepository.plan(updates=update, **args) == ([], [], None)
    update.diagnosis = DiagnosisAssessment(category="unknown", summary="No proof")
    with pytest.raises(HypothesisLineageError, match="matching observed hypothesis"):
        HypothesisLineageRepository.plan(updates=update, **args)
    assert "diagnosis must be null" in incident_task_instructions("hypothesis_update")


def test_untrusted_provider_cannot_override_local_plan_budget():
    from agentops.llm import DiagnosticPlan

    transport = Transport()
    transport.reply["message"]["content"] = json.dumps(
        {"steps": ["get_service_status"] * 5, "reasoning_summary": "bounded fixture"}
    )
    with pytest.raises(LLMProviderError) as caught:
        client(transport).generate_structured(
            task="diagnostic_plan",
            messages=build_prompt_messages("diagnostic_plan", {"service": "fictional-service"}),
            response_model=DiagnosticPlan,
            config=ModelConfig(model=MODEL, timeout_seconds=70),
        )
    assert caught.value.code == "LLMOutputInvalid"
    assert caught.value.usage["input_tokens"] == 31
    assert len(transport.calls) == 2
