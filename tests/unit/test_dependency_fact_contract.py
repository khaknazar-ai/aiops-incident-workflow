"""New offline fact contracts; controlled choices do not measure model quality."""

import json
from copy import deepcopy
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agentops.journal_contract import observed_facts, safe_hypothesis
from agentops.llm import HypothesisClaimSnapshot, HypothesisSnapshot, ObservedFact
from agentops.native_hypotheses import HypothesisProjection, NativeHypothesisUpdate


def observations():
    return [
        {
            "observation_id": str(uuid4()),
            "tool_name": "get_service_status",
            "payload": {
                "health": "healthy",
                "version": "v6.3.2",
                "dependencies": {
                    "private-name-CANARY-a": "healthy",
                    "private-name-CANARY-b": "unavailable",
                    "private-name-CANARY-c": "unreachable",
                },
            },
        },
        {
            "observation_id": str(uuid4()),
            "tool_name": "query_metrics",
            "payload": {"metrics": {"error_rate": 0.07}},
        },
    ]


def test_dependency_status_extends_catalog_without_rewriting_existing_facts():
    source = observations()
    before = deepcopy(source)
    legacy = deepcopy(source)
    legacy[0]["payload"].pop("dependencies")
    prefix = observed_facts(legacy)
    result = observed_facts(source)
    assert result[: len(prefix)] == prefix
    dependency = result[len(prefix) :]
    assert [item.value for item in dependency] == ["healthy", "unavailable", "unreachable"]
    assert all(item.label == "Dependency health" for item in dependency)
    assert len({item.id for item in dependency}) == 3
    assert source == before
    source[0]["payload"]["dependencies"] = dict(
        reversed(list(source[0]["payload"]["dependencies"].items()))
    )
    assert {item.id: item for item in observed_facts(source)} == {item.id: item for item in result}
    assert "private-name-CANARY" not in json.dumps(
        [item.model_dump(mode="json") for item in result]
    )


def test_dependency_status_rejects_untrusted_values_and_bounds_the_projection():
    source = observations()[:1]
    source[0]["payload"]["dependencies"] = {
        "a": "private-status-CANARY",
        "b": True,
        "c": 17,
        "d": {"nested": "unavailable"},
        "e": "v1.2.3",
        "f": "unknown",
        "g" * 1001: "unavailable",
    }
    result = observed_facts(source)
    assert [item.value for item in result if item.label == "Dependency health"] == ["unknown"]
    assert "private-status-CANARY" not in json.dumps(
        [item.model_dump(mode="json") for item in result]
    )
    source[0]["payload"]["dependencies"] = {str(index): "unavailable" for index in range(30)}
    assert sum(item.label == "Dependency health" for item in observed_facts(source)) == 20
    source[0]["tool_name"] = "search_logs"
    assert not any(item.label == "Dependency health" for item in observed_facts(source))
    for label in ("Service health", "Deployment status", "Deployment version", "Error rate"):
        with pytest.raises(ValidationError):
            ObservedFact(id=uuid4(), observation_id=uuid4(), label=label, value="unavailable")


def test_native_dependency_reference_and_persisted_claim_keep_the_observed_value():
    source = observations()
    facts = observed_facts(source)
    projection = HypothesisProjection(
        {"observations": source, "fact_catalog": [fact.model_dump(mode="json") for fact in facts]}
    )
    cause = next(ref for ref, fact in projection.facts.items() if fact.value == "unavailable")
    effect = next(ref for ref, fact in projection.facts.items() if fact.label == "Error rate")
    assert (
        cause
        in projection.schema()["$defs"]["NativeHypothesis"]["properties"]["cause_fact"]["enum"]
    )
    # Explicit transport double choice: tests representability, not causal correctness.
    decision = NativeHypothesisUpdate(
        hypotheses=[
            {
                "existing": None,
                "category": "unknown",
                "confidence": 0.2,
                "status": "proposed",
                "cause_fact": cause,
                "effect_fact": effect,
                "relation": "associated_with",
                "evidence_polarity": "supporting",
            }
        ],
        needs_more_evidence=True,
        recommended_next_focus="",
        diagnosis_index=None,
        diagnosis_evidence_refs=[],
    )
    result = projection.project(decision).hypotheses[0]
    assert result.claim.cause_fact_id == projection.facts[cause].id
    assert set(result.supporting_observation_ids) == {fact.observation_id for fact in facts}
    now = datetime.now(UTC)
    snapshot = HypothesisSnapshot(
        id=uuid4(),
        run_id=uuid4(),
        version_id=uuid4(),
        version=1,
        category=result.category,
        confidence=result.confidence,
        status=result.status,
        supporting_observation_ids=result.supporting_observation_ids,
        contradicting_observation_ids=[],
        decision_id=uuid4(),
        created_at=now,
        updated_at=now,
        claim=HypothesisClaimSnapshot(
            cause=projection.facts[cause],
            effect=projection.facts[effect],
            relation=result.claim.relation,
        ),
    )
    raw = snapshot.model_dump(mode="json")
    assert safe_hypothesis(json.loads(json.dumps(raw))) == raw
    assert snapshot.summary == "Dependency health: unavailable associated with error rate: 0.07."
    assert "private-name-CANARY" not in json.dumps(raw)


def test_schema_without_any_fact_has_no_empty_enum_and_allows_no_hypothesis():
    source = [
        {
            "observation_id": str(uuid4()),
            "tool_name": "get_service_config",
            "payload": {"service": "component", "values": {"some_setting": "77"}},
        }
    ]
    facts = observed_facts(source)
    assert facts == []
    schema = HypothesisProjection({"observations": source, "fact_catalog": []}).schema()

    def enums(node):
        if isinstance(node, dict):
            if "enum" in node:
                yield node["enum"]
            for value in node.values():
                yield from enums(value)
        elif isinstance(node, list):
            for value in node:
                yield from enums(value)

    assert all(enums(schema)) and list(enums(schema))
    assert schema["properties"]["hypotheses"]["maxItems"] == 0
