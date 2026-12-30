"""Review corrections at the finite observed-fact privacy boundary."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from agentops.journal_contract import observed_facts
from agentops.llm import ObservedFact


@pytest.mark.parametrize(
    "label,value",
    [
        ("Service health", 12.0),
        ("Deployment version", "healthy"),
        ("Worker running", 1.0),
        ("Error rate", True),
    ],
)
def test_scalar_values_must_match_their_observed_field(label, value):
    with pytest.raises(ValidationError):
        ObservedFact(id=uuid4(), observation_id=uuid4(), label=label, value=value)


def test_projection_omits_private_text_and_malformed_containers_without_stringifying():
    marker = "fictional-private-observed-text-CANARY"
    evidence = [
        {
            "observation_id": str(uuid4()),
            "payload": {
                "version": marker,
                "health": marker,
                "deployments": None,
                "metrics": {"error_rate": 0.084, "api_key": marker},
                "config": {"inventory_api_host": marker},
                "entries": [marker],
            },
        }
    ]
    facts = observed_facts(evidence)
    assert len(facts) == 1
    assert facts[0].label == "Error rate" and facts[0].value == 0.084
    assert marker not in facts[0].model_dump_json()


def test_known_config_target_is_a_stable_fingerprint_not_raw_free_text():
    import hashlib

    marker = "fictional-private-target-CANARY"
    observation_id = str(uuid4())
    payload = {"values": {"inventory_api_host": marker, "api_key": marker}}
    evidence = [{"observation_id": observation_id, "payload": payload}]
    first = observed_facts(evidence)
    assert len(first) == 1
    assert first[0].label == "Inventory API target fingerprint"
    assert first[0].value == "sha256:" + hashlib.sha256(marker.encode()).hexdigest()
    assert marker not in first[0].model_dump_json()
    assert observed_facts(evidence) == first
    payload["values"]["inventory_api_host"] = marker + "-changed"
    second = observed_facts(evidence)
    assert second[0].id == first[0].id and second[0].value != first[0].value


def test_first_version_survives_repeated_journal_projection_with_no_prior_version():
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from agentops.api.journal_view import timeline_entry
    from agentops.journal_contract import safe_facts, safe_projection
    from agentops.llm import HypothesisClaimSnapshot, HypothesisSnapshot

    observation_id = uuid4()
    snapshot = HypothesisSnapshot(
        id=uuid4(),
        run_id=uuid4(),
        version_id=uuid4(),
        version=1,
        category="unknown",
        confidence=0.4,
        status="proposed",
        supporting_observation_ids=[observation_id],
        contradicting_observation_ids=[],
        decision_id=uuid4(),
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        claim=HypothesisClaimSnapshot(
            cause=ObservedFact(
                id=uuid4(), observation_id=observation_id, label="Service health", value="degraded"
            ),
            effect=ObservedFact(
                id=uuid4(), observation_id=observation_id, label="Error rate", value=0.084
            ),
            relation="associated_with",
        ),
    )
    facts = safe_facts({"hypothesis_changes": [snapshot.model_dump(mode="json")]})
    for _ in range(4):
        facts = safe_facts(facts)
        assert len(facts["hypothesis_changes"]) == 1
    payload = safe_projection({"kind": "hypothesis", "phase": "completed", "facts": facts})
    rendered = timeline_entry(
        SimpleNamespace(
            id=uuid4(),
            event_type="journal.hypothesis.completed",
            payload_json=payload,
            occurred_at=datetime.now(UTC),
        )
    )
    assert "History · v1" in rendered and "PROPOSED" in rendered
    assert snapshot.summary in rendered
