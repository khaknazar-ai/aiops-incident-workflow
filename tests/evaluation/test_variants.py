from __future__ import annotations

from agentops.evaluation import build_manifest, run_evaluation
from agentops.evaluation.variants import EvaluationVariantSimulator
from agentops.simulator import ScenarioName, Simulator


def test_variant_view_changes_only_agent_visible_inputs() -> None:
    canonical = Simulator()
    canonical.load(ScenarioName.INVALID_CONFIGURATION)
    variant = EvaluationVariantSimulator("held-out-description-log-order")
    variant.load(ScenarioName.INVALID_CONFIGURATION)

    canonical_context = canonical.incident_context()
    variant_context = variant.incident_context()
    service = canonical_context["service_name"]
    canonical_logs = canonical.search_logs(service, " ", 20)["entries"]
    variant_logs = variant.search_logs(service, " ", 20)["entries"]

    assert variant_context["service_name"] == canonical_context["service_name"]
    assert variant_context["description"] != canonical_context["description"]
    assert variant_logs == list(reversed(canonical_logs))
    assert "root_cause" not in variant_context


def test_variant_cohort_is_executable_and_keeps_split_identity() -> None:
    manifest = build_manifest(77, split="variants")
    run = run_evaluation(mode="variants", seed=77)

    assert manifest.version == "s22-variants-v1"
    assert [case.split for case in manifest.cases] == ["development", "development", "held_out"]
    assert run.denominator == 3
    assert all(score.status == "pass" for score in run.scores)
    assert all(trajectory.mode == "graph" for trajectory in run.trajectories)
