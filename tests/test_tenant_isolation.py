"""Tenant isolation (A9): what one tenant can see, write and reach. Unit tests with fakes first; the Postgres tests at the
bottom need the docker database (RUN_DB_TESTS=1) and run in a throwaway schema with two tenants and one canary phrase each."""
import json
import os

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import vectordb_rag_troubleshooting as rag
from api import create_app
from helper import vector_database_helper_gemini as db
from helper.ingestion_store import fetch_parent, fetch_sentences, create_ingestion_tables, source_doc_ids, stored_hashes
from helper.run_store import InMemoryRunStore
from incident_agent_langgraph import build_incident_graph
from tenancy import NoTenantError, check_tenant_id, current_tenant, tenant_namespace, tenant_scope
from tests.test_api import CFG, _fake


# ---- the tenant in scope ---------------------------------------------------------------------------------------

def test_a_search_with_no_tenant_in_scope_fails_instead_of_searching_everyone(monkeypatch):
    from config import load_config
    store = load_config(environ={}).store
    monkeypatch.setattr(rag, "query_pg_vectors", lambda *a, **k: pytest.fail("the search must not run"))
    with tenant_scope("acme"):
        pass
    import contextvars
    outside = contextvars.Context()          # a fresh context: no tenant
    with pytest.raises(NoTenantError):
        outside.run(rag.query_vector_db, "lag", "dense", 3, "kb_tickets", store)
    with pytest.raises(NoTenantError):
        outside.run(rag.query_sources, ["acme:jira:X"], store)


def test_the_scope_nests_and_restores():
    assert current_tenant() == "acme"           # the conftest scope
    with tenant_scope("globex"):
        assert current_tenant() == "globex"
    assert current_tenant() == "acme"


@pytest.mark.parametrize("bad", ["", "Acme", "a b", "a;DROP", "x" * 64, "-lead", "a__b/c"])
def test_a_tenant_id_must_be_a_plain_slug(bad):
    with pytest.raises(ValueError):
        check_tenant_id(bad)


def test_pinecone_has_one_namespace_per_tenant_and_collection():
    assert tenant_namespace("acme", "kb_tickets") == "acme__kb_tickets" != tenant_namespace("globex", "kb_tickets")


def test_the_scope_reaches_the_parallel_search_steps_of_the_graph(monkeypatch):
    seen = []
    _fake(monkeypatch, True, [])
    original = rag.query_candidates

    def spy(symptom, table_name, **kwargs):
        seen.append(current_tenant())
        return original(symptom, table_name, **kwargs)
    monkeypatch.setattr(rag, "query_candidates", spy)
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    from incident_agent_langgraph import run_incident
    with tenant_scope("globex"):
        run_incident("MySQL replica lag keeps growing", CFG, graph=graph, thread_id="incident-g1")
    assert seen and set(seen) == {"globex"}


# ---- threads and runs belong to their tenant -------------------------------------------------------------------

KEYS = json.dumps({"key-acme": "acme", "key-globex": "globex"})


def two_tenant_client(monkeypatch):
    _fake(monkeypatch, True, [])
    monkeypatch.setenv("INCIDENT_API_KEYS", KEYS)
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    return TestClient(create_app(cfg=CFG, graph=graph, run_store=InMemoryRunStore())), graph


ACME, GLOBEX = {"X-API-Key": "key-acme"}, {"X-API-Key": "key-globex"}


def test_the_api_key_decides_the_tenant_and_an_unknown_key_is_refused(monkeypatch):
    client, graph = two_tenant_client(monkeypatch)
    with client:
        assert client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).status_code == 401
        assert client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}, headers={"X-API-Key": "nope"}).status_code == 401
        thread = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}, headers=GLOBEX).json()["thread_id"]
        assert graph.get_state({"configurable": {"thread_id": thread}}).values["tenant_id"] == "globex"


def test_another_tenants_incident_looks_like_no_incident(monkeypatch):
    client, _ = two_tenant_client(monkeypatch)
    with client:
        thread = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}, headers=ACME).json()["thread_id"]
        assert client.get(f"/incidents/{thread}", headers=ACME).status_code == 200
        for call in (lambda: client.get(f"/incidents/{thread}", headers=GLOBEX),
                     lambda: client.post(f"/incidents/{thread}/messages", json={"text": "hi"}, headers=GLOBEX),
                     lambda: client.post(f"/incidents/{thread}/messages?mode=async", json={"text": "hi"}, headers=GLOBEX),
                     lambda: client.post(f"/incidents/{thread}/version", json={"version": "8.0"}, headers=GLOBEX)):
            assert call().status_code == 404
        assert client.get("/incidents/incident-nothing", headers=GLOBEX).status_code == 404   # the same answer as for acme's thread


def test_another_tenants_run_cannot_be_read_or_cancelled(monkeypatch):
    client, _ = two_tenant_client(monkeypatch)
    with client:
        run_id = client.post("/incidents?mode=async", json={"symptom": "MySQL replica lag keeps growing"}, headers=ACME).json()["run_id"]
        assert client.get(f"/runs/{run_id}", headers=ACME).status_code == 200
        assert client.get(f"/runs/{run_id}", headers=GLOBEX).status_code == 404
        assert client.post(f"/runs/{run_id}/cancel", headers=GLOBEX).status_code == 404
        assert client.get(f"/runs/{run_id}", headers=ACME).json()["status"] == "queued"      # globex's cancel did nothing


def test_idempotency_keys_are_per_tenant(monkeypatch):
    client, _ = two_tenant_client(monkeypatch)
    with client:
        body = {"symptom": "MySQL replica lag keeps growing"}
        a = client.post("/incidents?mode=async", json=body, headers={**ACME, "Idempotency-Key": "same"}).json()
        g = client.post("/incidents?mode=async", json=body, headers={**GLOBEX, "Idempotency-Key": "same"}).json()
        again = client.post("/incidents?mode=async", json=body, headers={**ACME, "Idempotency-Key": "same"}).json()
        assert a["run_id"] != g["run_id"] and again == a


def test_the_worker_runs_a_queued_request_as_the_tenant_that_queued_it(monkeypatch):
    from tests.test_run_control import FAST
    from worker import Worker
    client, graph = two_tenant_client(monkeypatch)
    store = client.app.state.run_store if hasattr(client.app.state, "run_store") else None
    with client:
        store = client.app.state.run_store
        run_id = client.post("/incidents?mode=async", json={"symptom": "MySQL replica lag keeps growing"}, headers=GLOBEX).json()["run_id"]
        Worker(store, CFG, graph, "w1", FAST).process_one()      # the worker's own context is acme (conftest)
        thread = store.get(run_id)["thread_id"]
        assert graph.get_state({"configurable": {"thread_id": thread}}).values["tenant_id"] == "globex"


def test_a_single_key_opens_the_default_tenant(monkeypatch):
    _fake(monkeypatch, True, [])
    monkeypatch.delenv("INCIDENT_API_KEYS", raising=False)
    monkeypatch.setenv("INCIDENT_API_KEY", "only")
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    with TestClient(create_app(cfg=CFG, graph=graph, run_store=InMemoryRunStore())) as client:
        assert client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).status_code == 401
        created = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}, headers={"X-API-Key": "only"})
        assert created.status_code == 201
        assert graph.get_state({"configurable": {"thread_id": created.json()["thread_id"]}}).values["tenant_id"] == CFG.tenancy.default_tenant


# ---- Postgres: two tenants, one table, row-level security ------------------------------------------------------

needs_db = pytest.mark.skipif(os.getenv("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 with the docker Postgres running")
SCHEMA = "tenancy_test_a9"
VECTOR = [1.0] + [0.0] * 767


@pytest.fixture
def two_tenants(monkeypatch):
    monkeypatch.setattr(db, "embed_text", lambda *a, **k: VECTOR)
    table, sources = f"{SCHEMA}.kb_tickets", f"{SCHEMA}.kb_sources"
    with db.build_pg_connection(register_vec=False, db_target="docker") as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.commit()
    create_ingestion_tables(table, db_target="docker")
    db.create_sources_table(sources, db_target="docker")
    for tenant, phrase in (("acme", "alphacanary replication lag fix"), ("globex", "betacanary replication lag fix")):
        db.store_pg_record(f"{tenant} ticket", phrase, "general", {"jira_ref": f"{tenant}-1"}, table_name=table, db_target="docker", tenant_id=tenant)
        db.store_source_rows([{"doc_id": f"{tenant}:jira:{tenant}-1", "source_system": "jira", "content_type": "jira_issue", "title": "t",
                               "content_hash": "h", "lifecycle": "active"}], sources, tenant, db_target="docker")
    yield table, sources
    with db.build_pg_connection(register_vec=False, db_target="docker") as conn:
        conn.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
        conn.commit()


@needs_db
@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_a_tenant_searching_the_other_tenants_canary_gets_nothing_of_it(two_tenants, mode):
    table, _ = two_tenants
    hits = db.query_pg_vectors("betacanary", search_type=mode, top_k=10, table_name=table, db_target="docker", tenant_id="acme")
    assert hits and all("betacanary" not in hit["content"] for hit in hits)           # acme sees only its own
    own = db.query_pg_vectors("alphacanary", search_type=mode, top_k=10, table_name=table, db_target="docker", tenant_id="acme")
    assert [h["content"] for h in own] == ["alphacanary replication lag fix"]
    other = db.query_pg_vectors("alphacanary", search_type=mode, top_k=10, table_name=table, db_target="docker", tenant_id="globex")
    assert [h["content"] for h in other] == ["betacanary replication lag fix"]


@needs_db
def test_the_database_hides_other_tenants_rows_even_from_a_query_with_no_tenant_filter(two_tenants):
    table, sources = two_tenants
    with db.build_pg_connection(register_vec=False, db_target="docker", tenant_id="acme") as conn:
        assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1               # a buggy `SELECT *` still sees one tenant
        assert conn.execute(f"SELECT count(*) FROM {sources}").fetchone()[0] == 1
        assert conn.execute(f"SELECT count(*) FROM {table} WHERE content LIKE '%betacanary%'").fetchone()[0] == 0


@needs_db
def test_a_connection_with_no_tenant_set_sees_nothing(two_tenants):
    table, sources = two_tenants
    with db.build_pg_connection(register_vec=False, db_target="docker") as conn:
        conn.execute(f"SET ROLE {db.APP_ROLE}")
        for name in (table, sources, f"{table}_parents", f"{table}_sentences"):
            assert conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0] == 0
        conn.rollback()


@needs_db
def test_a_tenant_cannot_write_or_change_another_tenants_rows(two_tenants):
    import psycopg
    table, sources = two_tenants
    with db.build_pg_connection(register_vec=False, db_target="docker", tenant_id="acme") as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(f"INSERT INTO {sources} (doc_id, source_system, content_type, title, content_hash, tenant_id) "
                         f"VALUES ('globex:jira:forged', 'jira', 'jira_issue', 't', 'h', 'globex')")
        conn.rollback()
        assert conn.execute(f"UPDATE {table} SET title = 'hacked' WHERE tenant_id = 'globex'").rowcount == 0
        assert conn.execute(f"DELETE FROM {table} WHERE tenant_id = 'globex'").rowcount == 0
        conn.rollback()
    with db.build_pg_connection(register_vec=False, db_target="docker", tenant_id="globex") as conn:
        assert conn.execute(f"SELECT title FROM {table}").fetchall() == [("globex ticket",)]


@needs_db
def test_sources_hashes_and_ids_are_per_tenant(two_tenants):
    table, sources = two_tenants
    assert db.query_source_rows(["globex:jira:globex-1"], sources, "acme", db_target="docker") == []
    assert [r["doc_id"] for r in db.query_source_rows(["globex:jira:globex-1"], sources, "globex", db_target="docker")] == ["globex:jira:globex-1"]
    assert source_doc_ids(sources, "acme", "jira", db_target="docker") == {"acme:jira:acme-1"}
    assert stored_hashes(table, "acme", db_target="docker") == {}      # the records were stored by store_pg_record: no doc_id


@needs_db
def test_sentences_and_parents_are_per_tenant(two_tenants):
    table, _ = two_tenants
    for tenant in ("acme", "globex"):
        with db.build_pg_connection(register_vec=False, db_target="docker", tenant_id=tenant) as conn:
            conn.execute(f"INSERT INTO {table}_sentences (doc_id, sentence_index, tenant_id, content) VALUES (%s, 0, %s, %s)", (f"{tenant}:jira:T-1", tenant, f"{tenant} sentence"))
            conn.execute(f"INSERT INTO {table}_parents (chunk_id, tenant_id, doc_id, sentence_start, sentence_end, content) "
                         f"VALUES (%s, %s, %s, 0, 0, %s)", (f"{tenant}-p1", tenant, f"{tenant}:jira:T-1", f"{tenant} parent"))
            conn.commit()
    assert fetch_sentences("acme:jira:T-1", 0, 0, table, "acme", db_target="docker") == ["acme sentence"]
    assert fetch_sentences("globex:jira:T-1", 0, 0, table, "acme", db_target="docker") == []
    assert fetch_parent("globex-p1", table, "acme", db_target="docker") is None
    assert fetch_parent("globex-p1", table, "globex", db_target="docker") == "globex parent"


@needs_db
def test_rows_stored_before_tenancy_become_the_first_customers(two_tenants):
    table, _ = two_tenants
    with db.build_pg_connection(register_vec=False, db_target="docker") as conn:       # an old row: no tenant
        conn.execute(f"INSERT INTO {table} (title, category, content, metadata, embedding) VALUES ('old', 'general', 'legacy row', '{{}}', %s::vector)", (str(VECTOR),))
        conn.commit()
        db.secure_table(conn, table)           # what the next setup run does
        conn.commit()
    hits = db.query_pg_vectors("legacy", search_type="sparse", table_name=table, db_target="docker", tenant_id="acme")
    assert hits[0]["content"] == "legacy row"
    other = db.query_pg_vectors("legacy", search_type="sparse", table_name=table, db_target="docker", tenant_id="globex")
    assert all(h["content"] != "legacy row" for h in other)


@needs_db
def test_a_sources_table_made_before_tenancy_is_upgraded_from_its_doc_ids(two_tenants):
    _, sources = two_tenants
    old = f"{SCHEMA}.kb_sources_old"
    with db.build_pg_connection(register_vec=False, db_target="docker") as conn:
        conn.execute(f"CREATE TABLE {old} (doc_id TEXT PRIMARY KEY, source_system TEXT NOT NULL, content_type TEXT NOT NULL, title TEXT NOT NULL, "
                     f"url TEXT, category TEXT, lifecycle TEXT, owner TEXT, updated_at DATE, content_hash TEXT NOT NULL, seed_fingerprint TEXT)")
        conn.execute(f"INSERT INTO {old} (doc_id, source_system, content_type, title, content_hash) VALUES "
                     f"('globex:jira:G-1', 'jira', 'jira_issue', 't', 'h'), ('seed-row', 'seed', 'seed', 't', 'h')")
        conn.commit()
    db.create_sources_table(old, db_target="docker")
    assert [r["doc_id"] for r in db.query_source_rows(["globex:jira:G-1", "seed-row"], old, "globex", db_target="docker")] == ["globex:jira:G-1"]
    assert [r["doc_id"] for r in db.query_source_rows(["globex:jira:G-1", "seed-row"], old, "acme", db_target="docker")] == ["seed-row"]


@needs_db
def test_two_tenants_can_hold_the_same_doc_id_and_an_old_primary_key_is_widened(two_tenants):
    _, sources = two_tenants
    row = {"doc_id": "DBRE-118", "source_system": "seed", "content_type": "seed", "title": "t", "content_hash": "h"}
    db.store_source_rows([row], sources, "acme", db_target="docker")
    db.store_source_rows([row], sources, "globex", db_target="docker")          # would collide with acme's row on doc_id alone
    db.store_source_rows([{**row, "title": "changed"}], sources, "globex", db_target="docker")
    assert [r["title"] for r in db.query_source_rows(["DBRE-118"], sources, "acme", db_target="docker")] == ["t"]
    assert [r["title"] for r in db.query_source_rows(["DBRE-118"], sources, "globex", db_target="docker")] == ["changed"]
    db.create_sources_table(sources, db_target="docker")                          # setup run again: nothing to migrate, nothing breaks


def test_pinecone_reads_and_writes_use_the_tenants_namespace(monkeypatch):
    from config import load_config
    store = load_config(environ={}, overrides=["store.target=pinecone"]).store
    seen = []
    monkeypatch.setattr(rag, "query_pinecone", lambda text, search_type, top_k, table_name: seen.append(("query", table_name)) or [])
    monkeypatch.setattr(rag, "store_pinecone_record", lambda *a, table_name, **k: seen.append(("store", table_name)))
    monkeypatch.setattr(rag, "query_pinecone_count", lambda table_name: seen.append(("count", table_name)) or 0)
    for tenant in ("acme", "globex"):
        with tenant_scope(tenant):
            rag.query_vector_db("lag", "dense", 3, "kb_tickets", store)
            rag.store_record("t", "c", "general", {}, "kb_tickets", store)
            rag.query_store_count("kb_tickets", store)
    assert seen == [(kind, f"{t}__kb_tickets") for t in ("acme", "globex") for kind in ("query", "store", "count")]
