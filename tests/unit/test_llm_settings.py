from __future__ import annotations

import pytest

from agentops.llm import LLMConfigurationError, OpenAIResponsesClient
from agentops.settings import LLMSettings, create_llm_client, create_llm_client_from_environment


class _Transport:
    def create(self, *, request: dict[str, object], timeout_seconds: float) -> object:
        return {"status": "completed", "output_text": "{}"}


def test_settings_factory_requires_explicit_fake_mode() -> None:
    client = create_llm_client(LLMSettings(provider="fake", model="fake-deterministic"))

    assert client.__class__.__name__ == "FakeLLMClient"


def test_settings_factory_rejects_unknown_provider() -> None:
    with pytest.raises(LLMConfigurationError, match="unsupported"):
        create_llm_client(LLMSettings(provider="mystery", model="mystery"))


def test_settings_factory_rejects_live_provider_without_secret() -> None:
    with pytest.raises(LLMConfigurationError, match="API_KEY"):
        create_llm_client(LLMSettings(provider="openai_responses", model="gpt-test"))


def test_settings_factory_builds_live_client_only_with_explicit_secret() -> None:
    settings = LLMSettings(
        provider="openai_responses",
        protocol="responses",
        model="gpt-test",
        api_key="secret-value",
        max_retries=1,
    )
    client = create_llm_client(settings, transport=_Transport())

    assert isinstance(client, OpenAIResponsesClient)
    assert "secret-value" not in repr(settings)
    assert settings.model_config_for().max_retries == 1


def test_environment_factory_does_not_default_to_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTOPS_LLM_PROVIDER", raising=False)
    with pytest.raises(LLMConfigurationError, match="AGENTOPS_LLM_PROVIDER"):
        create_llm_client_from_environment()


def test_environment_factory_parses_explicit_fake_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTOPS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("AGENTOPS_LLM_MODEL", "offline-test")
    monkeypatch.setenv("AGENTOPS_LLM_MAX_RETRIES", "2")

    client, config = create_llm_client_from_environment()

    assert client.__class__.__name__ == "FakeLLMClient"
    assert config.model == "offline-test"
    assert config.max_retries == 2


def test_live_provider_rejects_fake_model_name() -> None:
    with pytest.raises(LLMConfigurationError, match="non-fake model"):
        create_llm_client(
            LLMSettings(
                provider="openai_responses",
                protocol="responses",
                model="fake-deterministic",
                api_key="secret-value",
            ),
            transport=_Transport(),
        )
