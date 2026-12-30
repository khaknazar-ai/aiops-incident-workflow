import re
from dataclasses import replace

import pytest

import agentops.evaluation.runner as evaluation_runner
from agentops.api.schemas import EvaluationCreate
from agentops.evaluation.baseline import run_rule_baseline
from agentops.llm import LLMConfigurationError
from agentops.ollama import OllamaClient
from agentops.settings import LLMSettings


def _ollama_settings(*, base_url: str = "http://127.0.0.1:11434") -> LLMSettings:
    return LLMSettings(
        provider="ollama",
        protocol="ollama_chat",
        model="qwen3.5:9b-q4_K_M",
        model_digest="a" * 64,
        base_url=base_url,
        timeout_seconds=30,
        max_retries=0,
    )


def _settings_from_environment(monkeypatch, settings: LLMSettings) -> None:
    monkeypatch.setattr(
        evaluation_runner.LLMSettings,
        "from_environment",
        classmethod(lambda _cls: settings),
    )
    monkeypatch.setattr(evaluation_runner, "working_tree_revision", lambda: "wt-sha256:test")


def test_ollama_cohort_uses_pinned_local_client_and_records_model_provenance(monkeypatch) -> None:
    settings = _ollama_settings().model_copy(update={"think": True, "num_predict": 4096})
    _settings_from_environment(monkeypatch, settings)
    monkeypatch.setenv("AGENTOPS_RUN_MAX_ACTIVE_SECONDS", "600")
    observed: list[str] = []

    def capture_graph(case, simulator, *, llm, model_config, mode, max_active_seconds):
        assert isinstance(llm, OllamaClient)
        assert llm.model == settings.model
        assert llm.model_digest == settings.model_digest
        assert model_config.model == settings.model
        assert model_config.max_retries == 0
        assert mode == "ollama"
        assert max_active_seconds == 600
        assert llm.think is True and llm.num_predict == 4096
        observed.append(case.case_id)
        return replace(run_rule_baseline(case, simulator, mode=mode), mode=mode)

    monkeypatch.setattr(evaluation_runner, "run_graph_trajectory", capture_graph)
    run = evaluation_runner.run_evaluation(mode="ollama", seed=77)

    assert len(observed) == 5
    assert [item.case_id for item in run.trajectories] == observed
    assert run.model_provenance["provider"] == "ollama"
    assert run.model_provenance["model"] == settings.model
    assert run.model_provenance["model_digest"] == settings.model_digest
    assert run.model_provenance["max_retries"] == 0
    assert run.model_provenance["think"] is True
    assert run.model_provenance["max_active_seconds"] == 600
    assert re.fullmatch(r"[0-9a-f]{64}", run.model_provenance["configuration_id"])
    report = run.as_dict()
    assert report["cohort"] == "live_local_ollama"
    assert report["model_provenance"]["model_digest"] == settings.model_digest
    assert report["external_llm_benchmark"] is False
    assert EvaluationCreate(mode="ollama", seed=77).mode == "ollama"


@pytest.mark.parametrize("budget", ["nan", "inf", "0", "1801", "invalid"])
def test_ollama_cohort_rejects_invalid_active_budget_before_inference(monkeypatch, budget):
    _settings_from_environment(monkeypatch, _ollama_settings())
    monkeypatch.setenv("AGENTOPS_RUN_MAX_ACTIVE_SECONDS", budget)
    with pytest.raises(LLMConfigurationError, match="active budget"):
        evaluation_runner.run_evaluation(mode="ollama", seed=77)


def test_ollama_cohort_rejects_non_loopback_endpoint_before_running_cases(monkeypatch) -> None:
    settings = _ollama_settings(base_url="http://provider.example:11434")
    _settings_from_environment(monkeypatch, settings)
    monkeypatch.setattr(
        evaluation_runner,
        "run_graph_trajectory",
        lambda *_args, **_kwargs: pytest.fail("non-local endpoint must not start a case"),
    )

    with pytest.raises(LLMConfigurationError, match="loopback"):
        evaluation_runner.run_evaluation(mode="ollama", seed=77)


def test_ollama_cohort_rejects_another_provider_without_fallback(monkeypatch) -> None:
    settings = LLMSettings(provider="fake", protocol="fake", model="fake-deterministic")
    _settings_from_environment(monkeypatch, settings)
    monkeypatch.setattr(
        evaluation_runner,
        "run_graph_trajectory",
        lambda *_args, **_kwargs: pytest.fail("provider mismatch must not start a case"),
    )

    with pytest.raises(LLMConfigurationError, match="local Ollama"):
        evaluation_runner.run_evaluation(mode="ollama", seed=77)
