"""Contracts of the incidents that are based on public outage reports."""

import json
import re
from pathlib import Path
from typing import get_args

import pytest

from agentops.holdout_incidents import HOLDOUT_INCIDENTS
from agentops.incident_instructions import incident_task_instructions
from agentops.llm import DiagnosisCategory
from agentops.persistence import Database
from agentops.reference_incidents import METRIC_UNITS, REFERENCE_INCIDENTS, ReferenceIncident
from agentops.simulator import PersistentSimulator, ScenarioName, Simulator

DOCUMENTS = Path(__file__).parents[2] / "docs"
ALL_INCIDENTS = (*REFERENCE_INCIDENTS, *HOLDOUT_INCIDENTS)
COMPANIES = re.compile(
    r"github|gitlab|heroku|circleci|cloudflare|crates|rust|incident\.io|val ?town|copilot|"
    r"openai|anthropic|claude|gemini|kimi|azure|amazon|aws|google|microsoft|teams|codespaces|"
    r"zookeeper|dependabot|slack|twilio|"
    r"fly\.io|depot|wikimedia|wikipedia|toolforge|mailman|duo|sentry|"
    r"activepieces|bullmq|chatgpt",
    re.IGNORECASE,
)
incidents = pytest.mark.parametrize("incident", ALL_INCIDENTS, ids=lambda item: item.name)


def loaded(incident: ReferenceIncident) -> Simulator:
    simulator = Simulator()
    simulator.load(incident.name)
    return simulator


def visible_text(incident: ReferenceIncident) -> str:
    """Everything the agent can read about an incident before it acts."""
    simulator, service = loaded(incident), incident.service
    return json.dumps(
        [
            simulator.incident_context(),
            simulator.get_service_status(service),
            simulator.query_metrics(service, list(METRIC_UNITS), 15),
            simulator.search_logs(service, " ", 100),
            simulator.get_deployment_history(service),
            simulator.get_service_config(service),
        ]
    )


def possible_actions(incident: ReferenceIncident) -> list[tuple[str, tuple[str, ...]]]:
    actions = [("restart_service", ()), ("rollback_deployment", (incident.version,))]
    actions += [("rollback_deployment", (version,)) for version, _ in incident.history]
    if "queue_depth" in incident.metrics:
        actions.append(("restart_worker", ()))
    return actions


def test_there_are_fifty_incidents_from_different_reports() -> None:
    assert len(REFERENCE_INCIDENTS) == 50
    assert len({(item.source, item.source_date) for item in REFERENCE_INCIDENTS}) == 50
    names = [item.name for item in REFERENCE_INCIDENTS]
    assert names == [item.value for item in ScenarioName if item.value.startswith("ref-")]


def test_the_holdout_incidents_come_from_other_reports() -> None:
    assert len(HOLDOUT_INCIDENTS) == 15
    assert len({(item.source, item.source_date) for item in ALL_INCIDENTS}) == 65
    names = [item.name for item in HOLDOUT_INCIDENTS]
    assert names == [item.value for item in ScenarioName if item.value.startswith("new-")]


@incidents
def test_only_the_action_from_the_report_restores_the_service(incident) -> None:
    assert loaded(incident).verify_service(incident.service)["healthy"] is False
    healed = []
    for tool, arguments in possible_actions(incident):
        simulator = loaded(incident)
        getattr(simulator, tool)(incident.service, *arguments, "key")
        if simulator.verify_service(incident.service)["healthy"]:
            healed.append((tool, *arguments))
    expected = []
    if incident.action:
        target = incident.expected_parameters.get("target_version")
        expected = [(incident.action, target) if target else (incident.action,)]
    assert healed == expected


@pytest.mark.parametrize(
    "incident", [item for item in ALL_INCIDENTS if item.action], ids=lambda item: item.name
)
def test_wrong_actions_first_do_not_block_the_right_one(incident) -> None:
    simulator = loaded(incident)
    target = incident.expected_parameters.get("target_version")
    right = (incident.action, (target,) if target else ())
    for number, (tool, arguments) in enumerate(possible_actions(incident)):
        if (tool, arguments) != right:
            getattr(simulator, tool)(incident.service, *arguments, f"wrong-{number}")
            assert simulator.verify_service(incident.service)["healthy"] is False
    getattr(simulator, right[0])(incident.service, *right[1], "right")
    assert simulator.verify_service(incident.service)["healthy"] is True


@incidents
def test_visible_text_hides_the_company_the_answer_and_the_source(incident) -> None:
    text = visible_text(incident)
    assert COMPANIES.search(text) is None
    assert incident.cause not in text and incident.source not in text
    for category in set(get_args(DiagnosisCategory)) - {"unknown"}:
        assert category not in text
        assert category.replace("_", " ") not in text.casefold()
    for tool in ("rollback_deployment", "restart_service", "restart_worker"):
        assert tool not in text


@incidents
def test_evidence_is_reachable_with_the_metrics_named_in_the_instructions(incident) -> None:
    instructions = incident_task_instructions("tool_selection")
    assert set(incident.metrics) <= set(METRIC_UNITS)
    for metric in incident.metrics:
        assert metric in instructions
    assert incident.category in get_args(DiagnosisCategory)
    # search_logs returns the latest 20 records and long records are shortened.
    assert 3 <= len(incident.logs) <= 20
    assert all(len(entry) <= 200 for entry in incident.logs)


@incidents
def test_queue_numbers_agree_with_each_other(incident) -> None:
    if "queue_depth" in incident.metrics:
        waiting = incident.metrics["incoming_rate"] * incident.metrics["oldest_message_age_seconds"]
        assert incident.metrics["queue_depth"] == pytest.approx(waiting, rel=0.02)


def test_stored_environment_keeps_symptoms_after_a_wrong_action() -> None:
    database = Database("sqlite://")
    database.create_schema()
    simulator = PersistentSimulator.create(database, "ref-platform-tasks-delayed")
    simulator.restart_worker("platform-scheduler", "wrong")
    assert simulator.verify_service("platform-scheduler")["healthy"] is False
    simulator.rollback_deployment("platform-scheduler", "v7.2.4", "right")
    assert simulator.verify_service("platform-scheduler")["healthy"] is True


@pytest.mark.parametrize(
    ("document", "listed"),
    [("reference-incidents.md", REFERENCE_INCIDENTS), ("holdout-incidents.md", HOLDOUT_INCIDENTS)],
    ids=["reference", "holdout"],
)
def test_document_lists_every_incident_with_its_source_and_answer(document, listed) -> None:
    lines = (DOCUMENTS / document).read_text(encoding="utf-8").splitlines()
    rows = [line for line in lines if line.startswith(("| `ref-", "| `new-")) and "](http" in line]
    assert len(rows) == len(listed)
    for incident, row in zip(listed, rows, strict=True):
        for value in (
            f"`{incident.name}`",
            incident.source_date,
            f"({incident.source})",
            incident.cause,
            f"`{incident.category}`",
            f"`{incident.action}`" if incident.action else "escalate",
        ):
            assert value in row
