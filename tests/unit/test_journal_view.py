"""Lifecycle events describe run state rather than completion of an observation."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from agentops.api.journal_view import timeline_entry


@pytest.mark.parametrize("status", ["QUEUED", "RUNNING", "SUCCEEDED"])
def test_lifecycle_uses_actual_run_status_without_fictitious_attempt(status):
    row = SimpleNamespace(
        event_type="journal.run.completed",
        occurred_at=datetime.now(UTC),
        payload_json={
            "kind": "run",
            "name": "lifecycle",
            "phase": "completed",
            "attempt": 3,
            "facts": {"run_status": status},
        },
    )
    rendered = timeline_entry(row)
    visible_summary = rendered.split("<details>")[0]
    assert f">{status}</span>" in visible_summary
    assert "COMPLETED" not in visible_summary
    assert "Attempt" not in visible_summary
