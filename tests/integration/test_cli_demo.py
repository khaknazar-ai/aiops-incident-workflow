from __future__ import annotations

import json

from agentops.cli import main


def test_demo_cli_approve_reports_verified_local_outcome(capsys) -> None:
    assert main(["demo", "--scenario", "bad-deployment", "--decision", "approve"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["demo"] == "local-direct-runtime"
    assert payload["decision_applied"] is True
    assert payload["pending_run_status"] == "WAITING_FOR_APPROVAL"
    assert payload["run_status"] == "SUCCEEDED"
    assert payload["incident_status"] == "RESOLVED"
    assert payload["service"]["version"] == "v1.8.3"
    assert payload["rollback_log_count"] == 1
    assert payload["approval"]["decision"] == "approve"


def test_demo_cli_reject_reports_no_mutation(capsys) -> None:
    assert main(["demo", "--scenario", "bad-deployment", "--decision", "reject"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["decision_applied"] is True
    assert payload["run_status"] == "BLOCKED"
    assert payload["incident_status"] == "ESCALATED"
    assert payload["outcome"] == "escalated"
    assert payload["last_error_code"] == "ApprovalRejected"
    assert payload["service"]["version"] == "v1.8.4"
    assert payload["rollback_log_count"] == 0
    assert payload["approval"]["decision"] == "reject"
