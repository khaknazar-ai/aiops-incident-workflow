from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import pytest
from alembic.command import check, downgrade, upgrade
from alembic.config import Config
from sqlalchemy import MetaData, Table, create_engine, inspect, select


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
def test_postgres_environment_binding_preserves_referencing_tables(direction: str) -> None:
    output = StringIO()
    config = Config(str(Path("alembic.ini")), output_buffer=output)
    config.set_main_option("sqlalchemy.url", "postgresql+psycopg://localhost/migration_test")

    if direction == "upgrade":
        upgrade(config, "0012_command_processing_state:0013_run_environment_binding", sql=True)
    else:
        downgrade(config, "0013_run_environment_binding:0012_command_processing_state", sql=True)

    ddl = output.getvalue()
    assert "ALTER TABLE agent_runs" in ddl
    assert "DROP TABLE" not in ddl
    assert "DROP CONSTRAINT agent_runs_pkey" not in ddl
    assert "_alembic_batch_temp" not in ddl
    if direction == "upgrade":
        assert "ADD COLUMN environment_id" in ddl
        assert "REFERENCES simulation_environments (id)" in ddl
    else:
        assert "DROP COLUMN environment_id" in ddl


def test_clean_sqlite_alembic_upgrade_reaches_head(tmp_path: Path) -> None:
    database_path = tmp_path / "migration.sqlite"
    url = f"sqlite+pysqlite:///{database_path.as_posix()}"
    config = Config(str(Path("alembic.ini")))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))

    upgrade(config, "head")

    engine = create_engine(url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        outbox_columns = {column["name"] for column in inspector.get_columns("outbox_events")}
        run_columns = {column["name"] for column in inspector.get_columns("agent_runs")}
        evaluation_columns = {
            column["name"]: column for column in inspector.get_columns("evaluation_runs")
        }
        job_columns = {column["name"] for column in inspector.get_columns("evaluation_jobs")}
    finally:
        engine.dispose()

    assert {"cancel_requested_at"} <= run_columns
    assert evaluation_columns["source_revision"]["type"].length == 80
    assert {
        "active_slot",
        "status",
        "owner_token",
        "request_fingerprint",
        "expires_at",
    } <= job_columns

    assert {
        "processing_expires_at",
        "available_at",
        "dispatch_attempts",
        "claimed_by",
        "claimed_at",
        "last_error_code",
        "last_error_message",
        "processing_available_at",
        "processing_attempts",
        "processing_owner",
        "processing_started_at",
        "processed_at",
        "processing_error_code",
        "processing_error_message",
    } <= outbox_columns

    assert {
        "alembic_version",
        "incidents",
        "agent_runs",
        "actions",
        "approval_requests",
        "simulation_environments",
        "simulation_receipts",
        "run_observations",
        "executions",
        "approval_decisions",
        "audit_events",
        "outbox_events",
        "run_checkpoints",
        "run_budgets",
        "run_leases",
        "environment_reservations",
        "api_request_idempotency",
        "command_outcomes",
        "evaluation_runs",
        "evaluation_jobs",
        "browser_session_revocations",
    } <= tables


def test_0019_preserves_populated_0018_and_matches_metadata(tmp_path: Path) -> None:
    from sqlalchemy import text

    database_path = tmp_path / "session-migration.sqlite"
    url = f"sqlite+pysqlite:///{database_path.as_posix()}"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    upgrade(config, "0018_command_lease_expiry")
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO incidents (id,title,description,service_name,severity,status,"
                "detected_at,created_by,version) VALUES ('retained','retained UI incident',"
                "'fixture','payments','SEV2','OPEN','2026-10-16 00:00:00','fixture',1)"
            )
        )
    upgrade(config, "head")
    check(config)
    with engine.connect() as connection:
        assert (
            connection.execute(text("SELECT title FROM incidents WHERE id='retained'")).scalar_one()
            == "retained UI incident"
        )
        assert (
            connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            == "0023_incident_updated_at"
        )
        assert (
            connection.execute(
                text("SELECT count(*) FROM browser_session_revocations")
            ).scalar_one()
            == 0
        )
    engine.dispose()


def test_0019_postgres_ddl_is_additive_without_existing_table_rewrites() -> None:
    output = StringIO()
    config = Config("alembic.ini", output_buffer=output)
    config.set_main_option("sqlalchemy.url", "postgresql+psycopg://localhost/migration_test")
    upgrade(config, "0018_command_lease_expiry:0019_browser_session_revocations", sql=True)
    ddl = output.getvalue()
    assert "CREATE TABLE browser_session_revocations" in ddl
    assert "DROP TABLE" not in ddl and "ALTER TABLE incidents" not in ddl


def test_0018_preserves_populated_legacy_claim_and_outcome(tmp_path: Path) -> None:
    url = f"sqlite+pysqlite:///{(tmp_path / 'legacy.sqlite').as_posix()}"
    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", url)
    upgrade(config, "0017_evaluation_admission")
    engine = create_engine(url)
    metadata = MetaData()
    outbox = Table("outbox_events", metadata, autoload_with=engine)
    outcomes = Table("command_outcomes", metadata, autoload_with=engine)
    now = datetime(2026, 10, 13, tzinfo=UTC)
    try:
        with engine.begin() as connection:
            connection.execute(
                outbox.insert(),
                {
                    "id": "legacy-command",
                    "event_key": "legacy-key",
                    "event_type": "test.command",
                    "aggregate_type": "test",
                    "aggregate_id": "legacy-aggregate",
                    "payload_json": {"kept": True},
                    "created_at": now,
                    "published_at": now,
                    "processing_owner": "legacy-owner",
                    "processing_started_at": now,
                    "processing_attempts": 2,
                    "dispatch_attempts": 3,
                },
            )
            connection.execute(
                outcomes.insert(),
                {
                    "id": "legacy-outcome",
                    "event_id": "legacy-command",
                    "event_key": "legacy-key",
                    "event_type": "test.command",
                    "aggregate_type": "test",
                    "aggregate_id": "legacy-aggregate",
                    "status": "RETRY",
                    "attempt": 1,
                    "created_at": now,
                    "updated_at": now,
                },
            )
        upgrade(config, "head")
        upgraded = Table("outbox_events", MetaData(), autoload_with=engine)
        with engine.connect() as connection:
            row = connection.execute(select(upgraded)).mappings().one()
            outcome = connection.execute(select(outcomes)).mappings().one()
        assert row["processing_expires_at"] is None
        assert row["processing_owner"] == "legacy-owner"
        assert row["processing_attempts"] == 2 and row["dispatch_attempts"] == 3
        assert row["payload_json"] == {"kept": True}
        assert row["processed_at"] is None
        assert outcome["event_id"] == "legacy-command" and outcome["attempt"] == 1
    finally:
        engine.dispose()
