from agentops.incident_instructions import incident_task_instructions


def test_remediation_instruction_requires_complete_observed_source_set():
    instructions = incident_task_instructions("remediation_proposal")

    assert "every distinct observed tool name" in instructions
    assert "exactly once" in instructions
    assert "not a claim that every source supports the action" in instructions
    assert (
        "restart_service only when observations support an independent local-process fault"
        in instructions
    )
    assert "canonical-" not in instructions


def test_dependency_diagnosis_compares_configuration_and_resolution_evidence():
    plan = incident_task_instructions("diagnostic_plan")
    hypothesis = incident_task_instructions("hypothesis_update")
    remediation = incident_task_instructions("remediation_proposal")

    assert "prioritize service configuration and a broad log sample" in plan
    assert "An unreachable dependency or DNS error is a symptom" in hypothesis
    assert "configured endpoint is valid" in hypothesis
    assert "restarting a service does not repair an invalid dependency endpoint" in remediation
