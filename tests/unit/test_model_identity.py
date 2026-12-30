"""Identity uses semantic inputs without retaining secrets or endpoint text."""

import json

import pytest
from pydantic import ValidationError

from agentops.llm import (
    FakeLLMClient,
    LLMConfigurationError,
    LLMResult,
    ModelConfig,
    OpenAIResponsesClient,
)
from agentops.model_identity import ModelConfigurationIdentity, model_configuration_identity
from agentops.settings import LLMSettings, create_llm_client


def test_credentials_and_endpoint_text_never_enter_descriptor() -> None:
    # Deliberately fictional markers; no environment or external provider is used.
    first = OpenAIResponsesClient(api_key="fictional-key-one")
    config = ModelConfig(
        model="private-model-label",
        base_url="https://fictional-user:fictional-password@EXAMPLE.invalid:443/v1/?key=fictional-query#private",
    )
    identity = model_configuration_identity(first, config)
    rotated = model_configuration_identity(
        OpenAIResponsesClient(api_key="fictional-key-two"),
        config.model_copy(update={"base_url": "https://example.invalid/v1?key=rotated"}),
    )
    assert identity.configuration_id == rotated.configuration_id
    payload = json.dumps(identity.model_dump())
    for marker in ("fictional", "private-model-label", "example.invalid", "https://", "api_key"):
        assert marker not in payload
    assert ModelConfigurationIdentity.model_validate_json(payload) == identity


@pytest.mark.parametrize(
    "change",
    [
        {"model": "model-two"},
        {"temperature": 0.5},
        {"max_output_chars": 4000},
        {"base_url": "https://other.invalid/v1"},
        {"base_url": "https://example.invalid/v2"},
    ],
)
def test_semantic_inputs_change_identity(change: dict) -> None:
    client = OpenAIResponsesClient(api_key="fictional-key")
    config = ModelConfig(model="model-one", base_url="https://example.invalid/v1")
    assert (
        model_configuration_identity(client, config).configuration_id
        != model_configuration_identity(client, config.model_copy(update=change)).configuration_id
    )


def test_operational_settings_and_provider_aliases_are_compatible() -> None:
    first = LLMSettings(provider="FAKE", protocol="responses")
    second = LLMSettings(provider="offline", protocol="offline", timeout_seconds=23, max_retries=2)
    a = model_configuration_identity(create_llm_client(first), first.model_config_for())
    b = model_configuration_identity(create_llm_client(second), second.model_config_for())
    assert a.configuration_id == b.configuration_id
    assert a.timeout_seconds != b.timeout_seconds
    assert a.max_retries != b.max_retries


def test_effective_adapter_endpoint_is_bound_and_fake_ignores_unused_url() -> None:
    client = OpenAIResponsesClient(api_key="fictional", base_url="https://example.invalid/v1")
    a = model_configuration_identity(client, ModelConfig())
    b = model_configuration_identity(client, ModelConfig(base_url="https://example.invalid/v1/"))
    assert a.configuration_id == b.configuration_id
    fake = FakeLLMClient()
    assert (
        model_configuration_identity(fake, ModelConfig()).configuration_id
        == model_configuration_identity(
            fake, ModelConfig(base_url="unused-private-text")
        ).configuration_id
    )
    assert a.configuration_id != model_configuration_identity(fake, ModelConfig()).configuration_id


def test_invalid_endpoint_error_is_generic_and_descriptor_rejects_raw_fields() -> None:
    client = OpenAIResponsesClient(api_key="fictional")
    with pytest.raises(LLMConfigurationError, match="model identity endpoint is invalid") as caught:
        model_configuration_identity(client, ModelConfig(base_url="fictional-private-value"))
    assert "fictional-private-value" not in str(caught.value)
    descriptor = model_configuration_identity(FakeLLMClient(), ModelConfig()).model_dump()
    with pytest.raises(ValidationError):
        ModelConfigurationIdentity.model_validate({**descriptor, "api_key": "fictional"})


def test_absent_usage_remains_unknown() -> None:
    result = LLMResult(output={}, model="fake-deterministic")
    assert result.input_tokens is result.output_tokens is None
    assert result.model_dump()["input_tokens"] is None


@pytest.mark.parametrize("query", ["api-version=next", "opaque=fictional-private-value"])
def test_unclassified_query_is_rejected_instead_of_assuming_compatibility(query) -> None:
    client = OpenAIResponsesClient(api_key="fictional")
    with pytest.raises(LLMConfigurationError) as caught:
        model_configuration_identity(
            client, ModelConfig(base_url=f"https://example.invalid/v1?{query}")
        )
    assert str(caught.value) == "model identity endpoint is invalid"


@pytest.mark.parametrize(
    "query", ["KEY=fictional", "token=fictional&signature=fictional", "access_token="]
)
def test_credential_only_query_fields_do_not_change_route_identity(query) -> None:
    client = OpenAIResponsesClient(api_key="fictional")
    base = ModelConfig(base_url="https://example.invalid/v1")
    a = model_configuration_identity(client, base)
    b = model_configuration_identity(
        client, base.model_copy(update={"base_url": f"{base.base_url}?{query}"})
    )
    assert a.configuration_id == b.configuration_id


def test_blank_semantic_query_is_still_rejected() -> None:
    with pytest.raises(LLMConfigurationError):
        model_configuration_identity(
            OpenAIResponsesClient(api_key="fictional"),
            ModelConfig(base_url="https://example.invalid/v1?api-version="),
        )
