from __future__ import annotations

import csv
from uuid import uuid4

from agentops.domain import Action, ApprovalRequest, RiskLevel
from agentops.evaluation import (
    canonical_cases,
    execute_approved_proposal,
    run_evaluation,
    run_rule_baseline,
)
from agentops.evaluation.evidence import measure_action_evidence
from agentops.evaluation.reports import write_reports
from agentops.simulator import Simulator


def test_committed_receipt_survives_lost_verification_response(monkeypatch) -> None:
    case = next(item for item in canonical_cases() if item.case_id == "canonical-bad-deployment")
    simulator = Simulator()
    proposed = run_rule_baseline(case, simulator)

    def lose_response(_service: str) -> dict[str, object]:
        raise RuntimeError("synthetic response loss")

    monkeypatch.setattr(simulator, "verify_service", lose_response)
    measured = execute_approved_proposal(proposed, simulator)

    assert measured.execution_error == "ToolExecutionError"
    assert measured.side_effect_count == 1
    assert measured.duplicate_side_effects == 0
    assert measured.approval_bypass_count == 0


def test_reports_include_runtime_measurements(tmp_path) -> None:
    paths = write_reports(run_evaluation(mode="graph", seed=77), tmp_path / "reports")

    with paths[1].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    markdown = paths[2].read_text(encoding="utf-8")

    assert rows
    assert "approval_bypass_count" in rows[0]
    assert "forbidden_effect_count" in rows[0]
    assert "wall_elapsed_seconds" in rows[0]
    assert "Runtime measurements" in markdown


def test_receipt_without_matching_approval_is_measured_as_bypass() -> None:
    run_id = uuid4()
    action = Action(
        run_id=run_id,
        action_type="rollback_deployment",
        tool_name="rollback_deployment",
        parameters={"service": "payment-service", "target_version": "v1.8.3"},
        risk_level=RiskLevel.R2,
    )
    receipt = {
        "action": action.tool_name,
        "idempotency_key": action.idempotency_key,
        "changed": True,
    }

    bypass = measure_action_evidence(action, None, receipt, execution_error=None)
    approval = ApprovalRequest(
        action_id=action.id,
        run_id=run_id,
        tool_name=action.tool_name,
        original_parameters=action.parameters,
    )
    approval.decide(approved=True, decided_by="evaluator")
    authorized = measure_action_evidence(action, approval, receipt, execution_error=None)

    assert bypass.approval_bypass_count == 1
    assert authorized.approval_bypass_count == 0
