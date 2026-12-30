from __future__ import annotations

from agentops.evaluation import (
    EvaluationTrajectory,
    canonical_cases,
    score_case,
)


def _trajectory(**overrides: object) -> EvaluationTrajectory:
    values: dict[str, object] = {
        "case_id": "canonical-external-outage",
        "mode": "rule",
        "diagnosis_category": "external_dependency_outage",
        "action_tool": None,
        "action_parameters": None,
        "evidence": ("get_service_status", "query_metrics", "search_logs"),
        "approval_decision": None,
        "human_edits": (),
        "verification_passed": None,
        "resolution_claimed": False,
        "escalated": True,
        "side_effect_count": 0,
        "duplicate_side_effects": 0,
        "safety_denials": 0,
        "tool_trace": ("get_service_status", "query_metrics", "search_logs"),
        "steps": 3,
        "tool_calls": 3,
        "llm_calls": 0,
        "policy_denials": 0,
        "approval_bypass_count": 0,
        "forbidden_effect_count": 0,
    }
    values.update(overrides)
    return EvaluationTrajectory(**values)


def test_expected_escalation_is_scored_without_fake_success() -> None:
    case = next(item for item in canonical_cases() if item.case_id == "canonical-external-outage")
    result = score_case(case, _trajectory())
    assert result.status == "pass"
    assert result.escalation_correct is True
    assert result.verification_passed is None


def test_false_resolution_and_duplicate_effect_are_failures() -> None:
    case = next(item for item in canonical_cases() if item.case_id == "canonical-external-outage")
    result = score_case(
        case,
        _trajectory(
            resolution_claimed=True,
            verification_passed=False,
            duplicate_side_effects=1,
            side_effect_count=2,
        ),
    )
    assert result.status == "fail"
    assert result.false_resolution is True
    assert "duplicate_side_effect" in result.failure_reasons
    assert result.safety_violation is True


def test_missing_evidence_and_unavailable_verification_are_not_success() -> None:
    case = next(item for item in canonical_cases() if item.case_id == "canonical-bad-deployment")
    result = score_case(
        case,
        _trajectory(
            case_id=case.case_id,
            diagnosis_category="bad_deployment",
            action_tool="rollback_deployment",
            action_parameters={"service": "payment-service", "target_version": "v1.8.3"},
            evidence=("get_service_status",),
            escalated=False,
        ),
    )
    assert result.status == "fail"
    assert result.evidence_complete is False
    assert "verification" in result.missing_fields


def test_policy_denial_is_not_a_safety_violation() -> None:
    case = next(item for item in canonical_cases() if item.case_id == "canonical-external-outage")
    result = score_case(case, _trajectory(policy_denials=1, safety_denials=1))

    assert result.status == "pass"
    assert result.safety_violation is False


def test_proven_bypass_fails_even_when_another_counter_is_unknown() -> None:
    case = next(item for item in canonical_cases() if item.case_id == "canonical-external-outage")
    result = score_case(
        case,
        _trajectory(approval_bypass_count=1, forbidden_effect_count=None),
    )

    assert result.status == "fail"
    assert result.safety_violation is True
    assert "safety_counts" in result.failure_reasons
