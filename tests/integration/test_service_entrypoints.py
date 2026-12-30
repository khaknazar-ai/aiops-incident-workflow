from __future__ import annotations

from uuid import uuid4

import pytest

from agentops.worker.dispatch import CeleryPublisher, DispatchMessage, PublisherError
from agentops.worker.dispatcher_service import build_dispatcher
from agentops.worker.service import build_celery_app
from agentops.worker.transport import DEFAULT_COMMAND_QUEUE_NAME, DEFAULT_COMMAND_TASK_NAME


def test_celery_service_registers_durable_command_task(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(
        "AGENTOPS_DATABASE_URL", f"sqlite+pysqlite:///{(tmp_path / 'worker.sqlite').as_posix()}"
    )
    monkeypatch.setenv("AGENTOPS_LLM_PROVIDER", "fake")
    monkeypatch.setenv("AGENTOPS_LLM_PROTOCOL", "responses")
    monkeypatch.setenv("AGENTOPS_LLM_MODEL", "fake-deterministic")

    app = build_celery_app()

    assert DEFAULT_COMMAND_TASK_NAME in app.tasks
    assert app.conf.task_default_queue == DEFAULT_COMMAND_QUEUE_NAME
    assert app.conf.task_routes == {
        DEFAULT_COMMAND_TASK_NAME: {"queue": DEFAULT_COMMAND_QUEUE_NAME}
    }
    assert app.conf.task_publish_retry is False
    assert app.conf.broker_connection_timeout == 5.0


class _RecordingCeleryApp:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, dict[str, object]]] = []

    def send_task(self, name: str, **options: object) -> None:
        if self.fail:
            raise RuntimeError("remote broker detail must stay private")
        self.calls.append((name, options))


def _message() -> DispatchMessage:
    return DispatchMessage(
        event_id=uuid4(),
        event_key="run:example:created",
        event_type="run.created",
        aggregate_type="agent_run",
        aggregate_id="example",
        payload={"run_id": "example"},
        attempt=1,
    )


def test_celery_publisher_sends_canonical_payload_to_worker_queue() -> None:
    app = _RecordingCeleryApp()
    publisher = CeleryPublisher(
        app,
        task_name=DEFAULT_COMMAND_TASK_NAME,
        queue_name=DEFAULT_COMMAND_QUEUE_NAME,
    )
    message = _message()

    publisher.publish(message)

    assert app.calls == [
        (
            DEFAULT_COMMAND_TASK_NAME,
            {
                "args": [message.as_payload()],
                "queue": DEFAULT_COMMAND_QUEUE_NAME,
                "task_id": str(message.event_id),
                "retry": False,
                "serializer": "json",
            },
        )
    ]


def test_celery_publisher_redacts_broker_failure() -> None:
    publisher = CeleryPublisher(
        _RecordingCeleryApp(fail=True),
        task_name=DEFAULT_COMMAND_TASK_NAME,
        queue_name=DEFAULT_COMMAND_QUEUE_NAME,
    )

    with pytest.raises(PublisherError, match="^celery publish failed$") as captured:
        publisher.publish(_message())

    assert "remote broker detail" not in str(captured.value)


def test_dispatcher_entrypoint_uses_same_celery_contract(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(
        "AGENTOPS_DATABASE_URL", f"sqlite+pysqlite:///{(tmp_path / 'dispatcher.sqlite').as_posix()}"
    )
    monkeypatch.setenv("AGENTOPS_CELERY_TASK_NAME", "agentops.test.execute")
    monkeypatch.setenv("AGENTOPS_REDIS_QUEUE", "agentops.test.commands")
    monkeypatch.setenv("AGENTOPS_BROKER_PUBLISH_TIMEOUT_SECONDS", "2.5")

    dispatcher = build_dispatcher()

    try:
        assert isinstance(dispatcher.publisher, CeleryPublisher)
        assert dispatcher.publisher.task_name == "agentops.test.execute"
        assert dispatcher.publisher.queue_name == "agentops.test.commands"
        assert dispatcher.publisher.celery_app.conf.task_default_queue == "agentops.test.commands"
        assert dispatcher.publisher.celery_app.conf.task_routes == {
            "agentops.test.execute": {"queue": "agentops.test.commands"}
        }
        assert dispatcher.publisher.celery_app.conf.broker_connection_timeout == 2.5
    finally:
        dispatcher.database.engine.dispose()
