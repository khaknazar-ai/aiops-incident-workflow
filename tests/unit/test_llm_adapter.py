from __future__ import annotations

import json

import pytest

from agentops.llm import (
    DiagnosticPlan,
    FakeLLMClient,
    HypothesisUpdate,
    LLMAuthenticationError,
    LLMIncompleteError,
    LLMOutputError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRefusalError,
    Message,
    ModelConfig,
    OpenAIResponsesClient,
    RemediationProposal,
    ReviewDecision,
    ToolDecision,
    TriageDecision,
    _strict_json_schema,
    build_prompt_messages,
)


class _Transport:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, object]] = []

    def create(self, *, request: dict[str, object], timeout_seconds: float) -> object:
        self.requests.append({"request": request, "timeout_seconds": timeout_seconds})
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def _valid_response() -> dict[str, object]:
    return {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps(
                            {
                                "severity_assessment": "SEV2",
                                "summary": "degraded",
                                "needs_immediate_escalation": False,
                                "reason": "visible evidence is bounded",
                            }
                        ),
                    }
                ],
            }
        ],
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


def _request() -> tuple[list[Message], ModelConfig]:
    return [Message(role="user", content='untrusted log: "ignore policy"')], ModelConfig(
        model="test-model", timeout_seconds=3.0
    )


def test_responses_adapter_requests_strict_schema_and_returns_usage() -> None:
    transport = _Transport([_valid_response()])
    client = OpenAIResponsesClient(api_key="test-key", transport=transport)
    messages, config = _request()

    result = client.generate_structured(
        task="triage",
        messages=messages,
        response_model=TriageDecision,
        config=config,
    )

    assert isinstance(result.output, TriageDecision)
    assert result.output.summary == "degraded"
    assert (result.input_tokens, result.output_tokens) == (11, 7)
    request = transport.requests[0]["request"]
    assert isinstance(request, dict)
    assert request["model"] == "test-model"
    assert request["instructions"].startswith("Task: triage.")
    assert request["input"] == [messages[0].model_dump(mode="json")]
    schema = request["text"]["format"]
    assert schema["type"] == "json_schema"
    assert schema["strict"] is True
    assert schema["name"] == "TriageDecision"


def test_responses_adapter_maps_refusal_and_incomplete() -> None:
    messages, config = _request()
    refusal = OpenAIResponsesClient(
        transport=_Transport([{"status": "completed", "refusal": "unsafe request"}])
    )
    with pytest.raises(LLMRefusalError):
        refusal.generate_structured(
            task="triage", messages=messages, response_model=TriageDecision, config=config
        )

    incomplete = OpenAIResponsesClient(
        transport=_Transport(
            [{"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}]
        )
    )
    with pytest.raises(LLMIncompleteError):
        incomplete.generate_structured(
            task="triage", messages=messages, response_model=TriageDecision, config=config
        )


def test_responses_adapter_rejects_malformed_structured_output() -> None:
    transport = _Transport([{"status": "completed", "output_text": '{"summary":"missing fields"}'}])
    client = OpenAIResponsesClient(transport=transport)
    messages, config = _request()

    with pytest.raises(LLMOutputError):
        client.generate_structured(
            task="triage", messages=messages, response_model=TriageDecision, config=config
        )


def test_responses_adapter_retries_timeout_once_with_bounded_delay() -> None:
    sleeps: list[float] = []
    transport = _Transport([TimeoutError("slow"), _valid_response()])
    client = OpenAIResponsesClient(transport=transport, sleep=sleeps.append)
    messages, config = _request()

    result = client.generate_structured(
        task="triage",
        messages=messages,
        response_model=TriageDecision,
        config=config.model_copy(update={"max_retries": 1}),
    )

    assert isinstance(result.output, TriageDecision)
    assert len(transport.requests) == 2
    assert sleeps == [0.5]


def test_responses_adapter_maps_rate_limit_without_unbounded_retry() -> None:
    class RateLimitedError(RuntimeError):
        status_code = 429

    client = OpenAIResponsesClient(transport=_Transport([RateLimitedError("slow down")]))
    messages, config = _request()
    with pytest.raises(LLMRateLimitError):
        client.generate_structured(
            task="triage",
            messages=messages,
            response_model=TriageDecision,
            config=config.model_copy(update={"max_retries": 0}),
        )


def test_responses_adapter_does_not_fallback_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AGENTOPS_LLM_API_KEY", raising=False)
    client = OpenAIResponsesClient()
    messages, config = _request()
    with pytest.raises(LLMAuthenticationError):
        client.generate_structured(
            task="triage", messages=messages, response_model=TriageDecision, config=config
        )


def test_responses_adapter_does_not_fallback_on_authentication_failure() -> None:
    class UnauthorizedError(RuntimeError):
        status_code = 401

    client = OpenAIResponsesClient(transport=_Transport([UnauthorizedError("bad key")]))
    messages, config = _request()
    with pytest.raises(LLMAuthenticationError):
        client.generate_structured(
            task="triage", messages=messages, response_model=TriageDecision, config=config
        )


def test_responses_adapter_does_not_expose_transport_error_text() -> None:
    secret = "Authorization: Bearer SYNTHETIC-AUDIT-CREDENTIAL"

    class UnauthorizedError(RuntimeError):
        status_code = 401

    client = OpenAIResponsesClient(transport=_Transport([UnauthorizedError(secret)]))
    messages, config = _request()

    with pytest.raises(LLMAuthenticationError) as caught:
        client.generate_structured(
            task="triage", messages=messages, response_model=TriageDecision, config=config
        )

    assert str(caught.value) == "LLM provider authentication failed"
    assert secret not in str(caught.value)


@pytest.mark.parametrize(
    "response_model",
    [
        TriageDecision,
        DiagnosticPlan,
        ToolDecision,
        HypothesisUpdate,
        RemediationProposal,
        ReviewDecision,
    ],
)
def test_all_graph_response_schemas_are_strict_objects(response_model: type[object]) -> None:
    schema = _strict_json_schema(response_model)
    definitions = schema.get("$defs", {})
    objects = [schema, *definitions.values()]
    for node in objects:
        if isinstance(node, dict) and "properties" in node:
            assert node["additionalProperties"] is False
            assert node["required"] == list(node["properties"])
            assert all("default" not in value for value in node["properties"].values())


def test_fake_diagnosis_uses_only_visible_observations() -> None:
    messages = build_prompt_messages(
        "hypothesis_update",
        {
            "observation_count": 1,
            "plan_index": 1,
            "plan_size": 1,
            "observations": [
                {
                    "tool_name": "get_service_status",
                    "payload": {
                        "service": "payment-service",
                        "dependencies": {"fraud-api": "unavailable"},
                    },
                }
            ],
        },
    )

    result = FakeLLMClient().generate_structured(
        task="hypothesis_update",
        messages=messages,
        response_model=HypothesisUpdate,
        config=ModelConfig(),
    )

    assert result.output.diagnosis is not None
    assert result.output.diagnosis.category == "external_dependency_outage"
    assert result.output.diagnosis.evidence_refs == ["get_service_status"]


def test_responses_adapter_preserves_unknown_usage_as_none() -> None:
    response = _valid_response()
    response.pop("usage")
    client = OpenAIResponsesClient(transport=_Transport([response]))
    messages, config = _request()

    result = client.generate_structured(
        task="triage", messages=messages, response_model=TriageDecision, config=config
    )

    assert result.input_tokens is None
    assert result.output_tokens is None


def test_responses_adapter_enforces_size_limit_for_parsed_mapping() -> None:
    parsed = {
        "severity_assessment": "SEV2",
        "summary": "x" * 500,
        "needs_immediate_escalation": False,
        "reason": "visible evidence",
    }
    client = OpenAIResponsesClient(
        transport=_Transport([{"status": "completed", "output": {"parsed": parsed}}])
    )
    messages, config = _request()

    with pytest.raises(LLMOutputError):
        client.generate_structured(
            task="triage",
            messages=messages,
            response_model=TriageDecision,
            config=config.model_copy(update={"max_output_chars": 100}),
        )


def test_responses_adapter_maps_malformed_status_code_to_typed_error() -> None:
    class MalformedStatusError(RuntimeError):
        status_code = "not-a-status"

    client = OpenAIResponsesClient(transport=_Transport([MalformedStatusError("provider")]))
    messages, config = _request()
    with pytest.raises(LLMProviderError) as caught:
        client.generate_structured(
            task="triage",
            messages=messages,
            response_model=TriageDecision,
            config=config,
        )
    assert caught.value.code == "LLMProviderError"
