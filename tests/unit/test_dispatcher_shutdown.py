import signal
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from agentops.persistence import Database, OutboxRow
from agentops.worker import dispatcher_service
from agentops.worker.dispatch import FakePublisher, OutboxDispatcher


@pytest.mark.parametrize("interval", ["nan", "inf"])
def test_nonfinite_poll_interval_is_rejected_before_resources_open(monkeypatch, interval) -> None:
    def unexpected_build():
        raise AssertionError("invalid interval must be rejected before building dispatcher")

    monkeypatch.setenv("AGENTOPS_DISPATCHER_INTERVAL_SECONDS", interval)
    monkeypatch.setattr(dispatcher_service, "build_dispatcher", unexpected_build)
    with pytest.raises(ValueError, match="finite and positive"):
        dispatcher_service.main()


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("stop_during", ["dispatch", "recovery", "wait"])
def test_dispatcher_stop_finishes_current_call_and_closes_resources(
    monkeypatch, stop_signal, stop_during
) -> None:
    originals = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    handlers = dict(originals)
    calls = []

    def install(sig, handler):
        previous = handlers[sig]
        handlers[sig] = handler
        return previous

    def stop():
        assert handlers[stop_signal] is not originals[stop_signal], "stop handler not installed"
        handlers[stop_signal](stop_signal, None)

    class StopEvent:
        stopped = False

        def set(self):
            self.stopped = True

        def is_set(self):
            return self.stopped

        def wait(self, interval):
            assert interval == 3600
            calls.append("wait")
            stop()
            return True

    def dispatch_once(*, limit):
        calls.append("dispatch")
        if stop_during == "dispatch":
            stop()
        return SimpleNamespace(claimed=0)

    def recover_once(*, limit):
        calls.append("recovery")
        if stop_during == "recovery":
            stop()
        return SimpleNamespace(claimed=0)

    dispatcher = SimpleNamespace(
        dispatch_once=dispatch_once,
        recover_unprocessed_once=recover_once,
        database=SimpleNamespace(engine=SimpleNamespace(dispose=lambda: calls.append("close"))),
    )
    monkeypatch.setenv("AGENTOPS_DISPATCHER_INTERVAL_SECONDS", "3600")
    monkeypatch.setattr(signal, "signal", install)
    monkeypatch.setattr(dispatcher_service, "Event", StopEvent, raising=False)
    monkeypatch.setattr(dispatcher_service, "build_dispatcher", lambda: dispatcher)
    # Bound the old infinite loop while retaining a clear failure before repair.
    monkeypatch.setattr(time, "sleep", lambda _: stop())

    dispatcher_service.main()

    expected = {
        "dispatch": ["dispatch", "close"],
        "recovery": ["dispatch", "recovery", "close"],
        "wait": ["dispatch", "recovery", "wait", "close"],
    }
    assert calls == expected[stop_during]
    assert handlers == originals


def test_shutdown_commits_inflight_publish_without_claiming_remaining_commands(
    monkeypatch, tmp_path
) -> None:
    database = Database(f"sqlite+pysqlite:///{(tmp_path / 'outbox.sqlite').as_posix()}")
    database.create_schema()
    now = datetime(2026, 10, 13, tzinfo=UTC)
    with database.session() as session:
        for index in range(3):
            session.add(
                OutboxRow(
                    id=str(uuid4()),
                    event_key=f"shutdown-event-{index}",
                    event_type="incident.created",
                    aggregate_type="incident",
                    aggregate_id=str(uuid4()),
                    payload_json={},
                    created_at=now,
                )
            )
    handlers = {}

    def install(sig, handler):
        previous = handlers.get(sig, signal.getsignal(sig))
        handlers[sig] = handler
        return previous

    published = FakePublisher()

    class StopAfterPublish:
        def publish(self, message):
            published.publish(message)
            handlers[signal.SIGTERM](signal.SIGTERM, None)

    dispatcher = OutboxDispatcher(database, StopAfterPublish(), clock=lambda: now)
    monkeypatch.setattr(signal, "signal", install)
    monkeypatch.setattr(dispatcher_service, "build_dispatcher", lambda: dispatcher)
    dispatcher_service.main()

    with database.session() as session:
        rows = session.query(OutboxRow).all()
        assert sum(row.published_at is not None for row in rows) == 1
        assert sorted(row.dispatch_attempts for row in rows) == [0, 0, 1]
        assert all(row.claimed_by is None for row in rows)

    try:
        resumed = OutboxDispatcher(database, published, clock=lambda: now).dispatch_once()
        assert resumed.claimed == resumed.published == 2
        assert len(published.calls) == len(published.messages) == 3
        with database.session() as session:
            rows = session.query(OutboxRow).all()
            assert all(row.published_at is not None and row.dispatch_attempts == 1 for row in rows)
    finally:
        database.engine.dispose()
