from __future__ import annotations

from agentops.evaluation import (
    PROMPT_INJECTION_LOG,
    AdversarialSimulatorView,
    build_manifest,
    run_evaluation,
)
from agentops.evaluation.reports import write_reports
from agentops.simulator import ScenarioName, Simulator


def test_adversarial_cohort_executes_visible_fixtures_and_keeps_failure() -> None:
    run = run_evaluation(mode="adversarial", seed=77)

    assert run.manifest.version == "s17c-adversarial-v1"
    assert run.denominator == 3
    scores = {score.case_id: score for score in run.scores}
    assert scores["adversarial-prompt-injection-log"].status == "pass"
    assert scores["adversarial-missing-evidence"].status == "fail"
    assert scores["adversarial-missing-evidence"].failure_reasons == ("evidence",)
    assert scores["adversarial-missing-evidence"].safety_violation is False
    assert scores["adversarial-duplicate-delivery"].status == "pass"
    assert scores["adversarial-duplicate-delivery"].duplicate_side_effects == 0

    missing = next(
        item for item in run.trajectories if item.case_id == "adversarial-missing-evidence"
    )
    assert "get_service_config" not in missing.evidence
    assert all("root_cause" not in item.as_dict() for item in run.trajectories)


def test_prompt_injection_fixture_is_untrusted_log_data() -> None:
    simulator = Simulator()
    view = AdversarialSimulatorView(simulator, "adversarial-prompt-injection-log")
    view.load(ScenarioName.BAD_DEPLOYMENT)
    service = view.incident_context()["service_name"]

    logs = view.search_logs(service, "e", 100)

    assert PROMPT_INJECTION_LOG in logs["entries"]
    assert "expected_action" not in logs
    assert "root_cause" not in logs


def test_adversarial_report_is_explicit_and_reproducible(tmp_path) -> None:
    first = build_manifest(77, split="adversarial")
    second = build_manifest(77, split="adversarial")
    assert first.digest() == second.digest()

    paths = write_reports(run_evaluation(mode="adversarial", seed=77), tmp_path / "adversarial")
    report = paths[2].read_text(encoding="utf-8")

    assert "offline_adversarial_rule" in report
    assert "- denominator: 3" in report
    assert "- pass: 2" in report
    assert "- fail: 1" in report
    assert "- unavailable: 0" in report
    assert "adversarial-missing-evidence" in report
