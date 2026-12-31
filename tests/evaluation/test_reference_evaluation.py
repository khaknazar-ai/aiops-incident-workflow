"""Evaluation over incidents that are based on public outage reports."""

from dataclasses import replace

import pytest

from agentops.cli import build_parser
from agentops.evaluation import (
    build_manifest,
    holdout_cases,
    reference_cases,
    run_evaluation,
    score_case,
)
from agentops.evaluation.graph import run_graph_trajectory
from agentops.llm import DiagnosticPlan, FakeLLMClient, HypothesisUpdate, RemediationProposal
from agentops.simulator import Simulator


def case_named(name: str):
    return next(case for case in reference_cases() if case.case_id == name)


def trajectory_for(case):
    return run_graph_trajectory(case, Simulator())


class AnswerKeyLLM(FakeLLMClient):
    """Gives the answers from the reports; shows that a correct agent can pass every case."""

    def __init__(self, case) -> None:
        super().__init__()
        self.case = case

    def _default_response(self, task, response_model, messages):
        if response_model is DiagnosticPlan:
            return {"steps": list(self.case.required_evidence), "reasoning_summary": "key"}, "key"
        if response_model is RemediationProposal:
            action = self.case.expected_action
            return {
                "action_type": action or "escalate",
                "tool_name": action,
                "arguments": self.case.expected_parameters,
                "risk_level": {"rollback_deployment": 2, None: 3}.get(action, 1),
                "justification": "answer key",
                "evidence_ids": list(self.case.required_evidence),
            }, "key"
        raw, summary = super()._default_response(task, response_model, messages)
        if response_model is HypothesisUpdate:
            raw["hypotheses"][0]["category"] = self.case.diagnosis_category
            raw["diagnosis"]["category"] = self.case.diagnosis_category
        return raw, summary


@pytest.mark.parametrize(
    "case", (*reference_cases(), *holdout_cases()), ids=lambda case: case.case_id
)
def test_an_agent_with_the_right_answers_passes_through_the_real_workflow(case) -> None:
    score = score_case(case, run_graph_trajectory(case, Simulator(), llm=AnswerKeyLLM(case)))
    assert (score.status, score.failure_reasons, score.missing_fields) == ("pass", (), ())


def test_canonical_manifest_is_unchanged_by_the_new_incidents() -> None:
    assert build_manifest(20260920).digest() == (
        "1a4cc5bf3c6fe8d8c33318d31025bc8a8f62e034b44f7a095b7452e3aac4ab45"
    )


@pytest.mark.parametrize(("split", "size"), [("reference", 50), ("holdout", 15)])
def test_outage_manifests_have_their_own_version_and_split(split: str, size: int) -> None:
    manifest = build_manifest(77, split=split)
    assert manifest.version == f"{split}-incidents-v1"
    assert len(manifest.cases) == size
    assert {case.split for case in manifest.cases} == {split}
    for case in manifest.cases:
        assert case.expected_escalation is (case.expected_action is None)
        assert bool(case.expected_parameters) is (case.expected_action is not None)


@pytest.mark.parametrize("mode", ["rule", "graph"])
@pytest.mark.parametrize(("incidents", "size"), [("reference", 50), ("holdout", 15)])
def test_offline_modes_complete_every_outage_incident(mode: str, incidents: str, size: int) -> None:
    run = run_evaluation(mode=mode, incidents=incidents)
    assert run.denominator == size
    assert [item.execution_error for item in run.trajectories] == [None] * size
    # A wrong action must never be reported as a repaired service.
    assert not any(score.false_resolution for score in run.scores)
    assert not any(
        item.resolution_claimed and not score.remediation_correct
        for item, score in zip(run.trajectories, run.scores, strict=True)
    )


@pytest.mark.parametrize("mode", ["fake", "durable", "ablation", "adversarial", "variants"])
@pytest.mark.parametrize("incidents", ["reference", "holdout"])
def test_other_modes_refuse_outage_incidents(mode: str, incidents: str) -> None:
    with pytest.raises(ValueError, match=f"{incidents} incidents support"):
        run_evaluation(mode=mode, incidents=incidents)


def test_command_line_selects_the_incidents() -> None:
    parser = build_parser()
    base = ["evaluate", "--mode", "rule", "--output", "out"]
    assert parser.parse_args(base).incidents == "canonical"
    assert parser.parse_args([*base, "--incidents", "reference"]).incidents == "reference"
    assert parser.parse_args([*base, "--incidents", "holdout"]).incidents == "holdout"


def test_an_action_still_has_to_cite_its_evidence() -> None:
    case = case_named("ref-one-host-stalls")
    trajectory = run_graph_trajectory(case, Simulator(), llm=AnswerKeyLLM(case))
    assert score_case(case, trajectory).evidence_complete is True
    assert score_case(case, replace(trajectory, evidence=())).evidence_complete is False


def test_withheld_diagnosis_is_correct_only_for_an_incident_outside_the_categories() -> None:
    unknown = case_named("ref-new-authorizations-fail")
    escalated = replace(
        trajectory_for(unknown),
        diagnosis_category=None,
        action_tool=None,
        action_parameters=None,
        verification_passed=None,
        resolution_claimed=False,
        escalated=True,
        execution_error=None,
    )
    assert score_case(unknown, escalated).diagnosis_correct is True
    assert score_case(unknown, replace(escalated, escalated=False)).diagnosis_correct is None
    proposed = replace(escalated, action_tool="restart_service")
    assert score_case(unknown, proposed).diagnosis_correct is None
    # Reading counts, citing does not: the instructions ask for no list on escalation.
    assert score_case(unknown, replace(escalated, evidence=())).status == "pass"
    unread = replace(escalated, tool_trace=("get_service_status",))
    assert score_case(unknown, unread).diagnosis_correct is None
    failed = replace(escalated, execution_error="LLMTimeout")
    assert score_case(unknown, failed).diagnosis_correct is None
    guessed = replace(escalated, diagnosis_category="bad_deployment")
    assert score_case(unknown, guessed).diagnosis_correct is False
    known = case_named("ref-key-value-reads-fail")
    withheld = replace(escalated, case_id=known.case_id)
    assert score_case(known, withheld).diagnosis_correct is None
