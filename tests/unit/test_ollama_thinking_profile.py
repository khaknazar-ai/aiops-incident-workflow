"""Thinking is explicit, bounded and part of durable model compatibility."""

import json

import pytest

from agentops.llm import (
    HypothesisUpdate,
    LLMConfigurationError,
    LLMProviderError,
    TriageDecision,
    build_prompt_messages,
)
from agentops.model_identity import model_configuration_identity
from agentops.settings import LLMSettings, create_llm_client


class RecordingTransport:
    def __init__(self):
        self.requests = []

    def request(self, path, payload, *, deadline):
        self.requests.append((path, payload))
        if path == "/api/tags":
            return {"models": [{"name": "local:test", "digest": "b" * 64}]}
        return {
            "model": "local:test",
            "done": True,
            "done_reason": "stop",
            "message": {
                "role": "assistant",
                "thinking": "This provider field must not enter the application output.",
                "content": json.dumps(
                    {
                        "severity_assessment": "SEV2",
                        "summary": "Observed degradation",
                        "needs_immediate_escalation": False,
                        "reason": "Inspect evidence",
                    }
                ),
            },
            "prompt_eval_count": 100,
            "eval_count": 200,
        }


@pytest.mark.parametrize("thinking", [False, True])
def test_environment_thinking_reaches_transport_and_identity(monkeypatch, thinking):
    for name, value in {
        "PROVIDER": "ollama",
        "PROTOCOL": "ollama_chat",
        "MODEL": "local:test",
        "MODEL_DIGEST": "b" * 64,
        "BASE_URL": "http://127.0.0.1:11434",
        "NUM_CTX": "16384",
        "NUM_PREDICT": "4096",
        "THINK": str(thinking).lower(),
        "TIMEOUT_SECONDS": "90",
        "MAX_RETRIES": "0",
    }.items():
        monkeypatch.setenv("AGENTOPS_LLM_" + name, value)
    settings = LLMSettings.from_environment()
    transport = RecordingTransport()
    client = create_llm_client(settings, ollama_transport=transport)
    config = settings.model_config_for()
    result = client.generate_structured(
        task="triage",
        messages=build_prompt_messages("triage", {"description": "Synthetic"}),
        response_model=TriageDecision,
        config=config,
    )
    request = transport.requests[-1][1]
    assert request["think"] is thinking
    assert request["options"] == {"temperature": 0.0, "num_ctx": 16384, "num_predict": 4096}
    assert result.output_tokens == 200
    assert "provider field" not in result.output.model_dump_json()
    assert [path for path, _ in transport.requests] == ["/api/tags", "/api/chat"]
    opposite = create_llm_client(settings.model_copy(update={"think": not thinking}))
    assert (
        model_configuration_identity(client, config).configuration_id
        != model_configuration_identity(opposite, config).configuration_id
    )


def test_invalid_thinking_environment_is_rejected_before_inference(monkeypatch):
    monkeypatch.setenv("AGENTOPS_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("AGENTOPS_LLM_THINK", "automatic")
    with pytest.raises(LLMConfigurationError, match="environment settings are invalid"):
        LLMSettings.from_environment()


def test_constructor_rejects_ambiguous_thinking_and_default_stays_off():
    settings = LLMSettings(
        provider="ollama",
        protocol="ollama_chat",
        model="local:test",
        model_digest="b" * 64,
        base_url="http://127.0.0.1:11434",
    )
    client = create_llm_client(settings)
    assert client.think is False
    with pytest.raises(LLMConfigurationError, match="explicit boolean"):
        create_llm_client(settings.model_copy(update={"think": "false"}))


def test_native_hypothesis_prompt_uses_one_reference_contract():
    class EmptyHypothesisTransport(RecordingTransport):
        def request(self, path, payload, *, deadline):
            data = super().request(path, payload, deadline=deadline)
            if path == "/api/chat":
                data["message"]["content"] = json.dumps(
                    {
                        "hypotheses": [],
                        "needs_more_evidence": True,
                        "recommended_next_focus": "collect observations",
                        "diagnosis_index": None,
                        "diagnosis_evidence_refs": [],
                    }
                )
            return data

    settings = LLMSettings(
        provider="ollama",
        protocol="ollama_chat",
        model="local:test",
        model_digest="b" * 64,
        base_url="http://127.0.0.1:11434",
        think=True,
    )
    transport = EmptyHypothesisTransport()
    client = create_llm_client(settings, ollama_transport=transport)
    result = client.generate_structured(
        task="hypothesis_update",
        messages=build_prompt_messages(
            "hypothesis_update",
            {
                "fact_catalog": [],
                "observations": [],
                "prior_hypotheses": [],
                "plan_size": 3,
                "plan_index": 0,
            },
        ),
        response_model=HypothesisUpdate,
        config=settings.model_config_for(),
    )
    request = transport.requests[-1][1]
    prompt = request["messages"][0]["content"]
    assert request["format"]["title"] == "NativeHypothesisUpdate"
    assert "diagnosis_evidence_refs" in prompt and "h-reference" in prompt
    assert "not proof of a remote outage" in prompt
    assert "opaque and cannot establish a cause" in prompt
    assert "previous_decision_id" not in prompt
    assert "supporting_observation_ids" not in prompt
    assert result.output.diagnosis is None and result.output.needs_more_evidence


def test_exhausted_thinking_budget_preserves_usage_without_retry_or_decision():
    class ExhaustedTransport(RecordingTransport):
        def request(self, path, payload, *, deadline):
            data = super().request(path, payload, deadline=deadline)
            if path == "/api/chat":
                data.update(done_reason="length", eval_count=4096)
                data["message"]["content"] = ""
            return data

    settings = LLMSettings(
        provider="ollama",
        protocol="ollama_chat",
        model="local:test",
        model_digest="b" * 64,
        base_url="http://127.0.0.1:11434",
        think=True,
        num_predict=4096,
    )
    transport = ExhaustedTransport()
    client = create_llm_client(settings, ollama_transport=transport)
    with pytest.raises(LLMProviderError) as caught:
        client.generate_structured(
            task="triage",
            messages=build_prompt_messages("triage", {"description": "Synthetic"}),
            response_model=TriageDecision,
            config=settings.model_config_for(),
        )
    assert caught.value.code == "LLMIncomplete"
    assert caught.value.attempts == 1
    assert caught.value.usage == {"input_tokens": 100, "output_tokens": 4096}
    assert [path for path, _ in transport.requests] == ["/api/tags", "/api/chat"]
