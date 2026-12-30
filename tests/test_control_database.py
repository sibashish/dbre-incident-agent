"""The control database (A13): checkpoints, sync cursors and locks live in Postgres whatever holds the vectors."""
import pytest

import ingestion
from config import load_config, resolve_control_target
from helper import checkpoint_helper
from tests.test_ingestion import CFG, STORE, TENANT, FakeConnector, fake_storage, make_doc


def cfg_with(*overrides):
    return load_config(environ={}, overrides=list(overrides))


def test_the_control_database_follows_the_store_by_default():
    cfg = cfg_with("store.target=aurora")
    assert cfg.control.target == "store" and resolve_control_target(cfg.store, cfg.control) == "aurora"


def test_a_pinecone_store_needs_the_control_database_named():
    cfg = cfg_with("store.target=pinecone")
    with pytest.raises(ValueError, match="control.target"):
        resolve_control_target(cfg.store, cfg.control)
    cfg = cfg_with("store.target=pinecone", "control.target=aurora")
    assert resolve_control_target(cfg.store, cfg.control) == "aurora"


def test_the_environment_can_name_the_control_target():
    assert load_config(environ={"CONTROL_TARGET": "aurora"}).control.target == "aurora"


def test_the_checkpointer_runs_on_the_control_database_with_a_pinecone_store(monkeypatch):
    seen = {}

    class Conn:
        def execute(self, sql): seen.setdefault("sql", []).append(sql)

    class Saver:
        def __init__(self, conn): seen["conn"] = conn
        def setup(self): seen["setup"] = True

    def connect(register_vec, db_target):
        seen["target"] = db_target
        return Conn()

    monkeypatch.setattr(checkpoint_helper, "build_pg_connection", connect)
    monkeypatch.setattr(checkpoint_helper, "PostgresSaver", Saver)
    cfg = cfg_with("conversation.checkpointer=postgres", "store.target=pinecone", "control.target=docker", "control.schema=control")
    checkpoint_helper.build_checkpointer(cfg)
    assert seen["target"] == "docker" and seen["setup"] and "CREATE SCHEMA IF NOT EXISTS control" in seen["sql"]


def test_the_checkpointer_still_refuses_a_pinecone_store_with_no_control_target():
    cfg = cfg_with("conversation.checkpointer=postgres", "store.target=pinecone")
    with pytest.raises(SystemExit, match="control.target"):
        checkpoint_helper.build_checkpointer(cfg)


def test_lock_and_cursor_use_the_control_target_not_the_store(monkeypatch):
    targets = {}
    stored, _ = fake_storage(monkeypatch, {})

    def spy(name):
        original = getattr(ingestion, name)
        def wrapper(*args, **kwargs):
            targets[name] = kwargs.get("db_target")
            return original(*args, **kwargs)
        monkeypatch.setattr(ingestion, name, wrapper)

    for name in ("sync_lock", "create_sync_state_table", "read_cursor", "write_cursor", "create_ingestion_tables"):
        spy(name)
    control = cfg_with("control.target=aurora", "control.schema=ctl").control
    ingestion.run_ingestion(FakeConnector([make_doc("jira", "DBRE-1", "DBRE-1: a")]), TENANT, STORE, STORE.tickets_table,
                            CFG.ingestion, control=control)
    assert {targets[n] for n in ("sync_lock", "create_sync_state_table", "read_cursor", "write_cursor")} == {"aurora"}
    assert targets["create_ingestion_tables"] == STORE.target == "docker"


def test_the_cursor_table_sits_in_the_control_schema(monkeypatch):
    tables = []
    fake_storage(monkeypatch, {})
    monkeypatch.setattr(ingestion, "create_sync_state_table", lambda table, **k: tables.append(table))
    control = cfg_with("control.schema=ctl").control
    ingestion.run_ingestion(FakeConnector([]), TENANT, STORE, STORE.tickets_table, CFG.ingestion, control=control)
    assert tables == ["ctl.sync_state"]
