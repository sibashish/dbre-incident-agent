"""The run queue (A14): enqueue through the API, claim and run in a worker, read the status. Fake graph pieces, an in-memory
store; the Postgres store has its own test at the bottom, which needs a database (RUN_DB_TESTS=1)."""
import os
import threading

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import worker
from api import create_app
from helper.run_store import InMemoryRunStore, PostgresRunStore
from incident_agent_langgraph import build_incident_graph
from tests.test_api import CFG, _fake


def make(monkeypatch, valid=True):
    llm_calls = []
    _fake(monkeypatch, valid, llm_calls)
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    store = InMemoryRunStore()
    return TestClient(create_app(cfg=CFG, graph=graph, run_store=store)), graph, store


def drain(store, graph, worker_id="w1"):
    return worker.run_worker(store, CFG, graph, worker_id, poll_seconds=0, once=True)


def test_async_incident_is_accepted_then_run_by_a_worker(monkeypatch):
    client, graph, store = make(monkeypatch)
    with client:
        accepted = client.post("/incidents?mode=async", json={"symptom": "MySQL replica lag keeps growing"})
        assert accepted.status_code == 202
        body = accepted.json()
        assert body["status"] == "queued" and accepted.headers["location"] == f"/runs/{body['run_id']}"
        assert client.get(f"/runs/{body['run_id']}").json()["status"] == "queued"
        assert drain(store, graph) == 1
        done = client.get(f"/runs/{body['run_id']}").json()
        assert done["status"] == "done" and done["thread_id"] == body["thread_id"]
        assert "DBRE-1" in done["result"]["references"] and done["result"]["guidance"] == "reply 1"
        assert client.get(f"/incidents/{body['thread_id']}").status_code == 200   # same thread, same checkpoint


def test_async_follow_up_on_the_same_thread(monkeypatch):
    client, graph, store = make(monkeypatch)
    with client:
        thread_id = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).json()["thread_id"]
        run_id = client.post(f"/incidents/{thread_id}/messages?mode=async", json={"text": "What first?"}).json()["run_id"]
        drain(store, graph)
        done = client.get(f"/runs/{run_id}").json()
        assert done["status"] == "done" and done["result"] == {"thread_id": thread_id, "reply": "reply 2"}


def test_a_request_the_incident_cannot_take_fails_the_run_with_the_sync_status(monkeypatch):
    client, graph, store = make(monkeypatch, valid=False)
    with client:
        thread_id = client.post("/incidents", json={"symptom": "What is the best pizza topping?"}).json()["thread_id"]
        run_id = client.post(f"/incidents/{thread_id}/messages?mode=async", json={"text": "hello"}).json()["run_id"]
        drain(store, graph)
        failed = client.get(f"/runs/{run_id}").json()
        assert failed["status"] == "failed" and failed["error"]["status"] == 409 and failed["result"] is None


def test_an_unknown_thread_is_refused_before_it_is_queued(monkeypatch):
    client, _, store = make(monkeypatch)
    with client:
        assert client.post("/incidents/incident-nope/messages?mode=async", json={"text": "hi"}).status_code == 404
        assert store.rows == {}


def test_a_crash_inside_a_run_fails_that_run_and_the_worker_goes_on(monkeypatch):
    client, graph, store = make(monkeypatch)
    import incident_runs
    calls = []

    def flaky(symptom, cfg, graph, thread_id, sources=None):
        calls.append(symptom)
        if len(calls) == 1:
            raise RuntimeError("provider down")
        return incident_runs.IncidentResponse(thread_id=thread_id, is_incident=True, references="r", guidance="g")

    monkeypatch.setattr(incident_runs, "start_incident", flaky)
    with client:
        first = client.post("/incidents?mode=async", json={"symptom": "first symptom"}).json()["run_id"]
        second = client.post("/incidents?mode=async", json={"symptom": "second symptom"}).json()["run_id"]
        assert drain(store, graph) == 2
        assert client.get(f"/runs/{first}").json()["error"] == {"status": 500, "detail": "RuntimeError: provider down"}
        assert client.get(f"/runs/{second}").json()["status"] == "done"


def test_without_a_run_store_async_is_503_and_sync_still_works(monkeypatch):
    _fake(monkeypatch, True, [])
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    import api
    monkeypatch.setattr(api, "build_run_store", lambda cfg: (_ for _ in ()).throw(ValueError("no postgres")))
    with TestClient(create_app(cfg=CFG, graph=graph)) as client:
        assert client.post("/incidents?mode=async", json={"symptom": "MySQL lag"}).status_code == 503
        assert client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).status_code == 201
        assert client.get("/runs/run-nope").status_code == 404


def test_one_thread_runs_one_at_a_time_in_order():
    store = InMemoryRunStore()
    a = store.enqueue("message", "t1", {"text": "a"}, "acme")
    b = store.enqueue("message", "t1", {"text": "b"}, "acme")
    c = store.enqueue("message", "t2", {"text": "c"}, "acme")
    first, second = store.claim("w1"), store.claim("w2")
    assert (first["run_id"], second["run_id"]) == (a, c)       # b waits: t1 is busy
    assert store.claim("w3") is None
    store.finish(a, "done", result={})
    assert store.claim("w3")["run_id"] == b


def test_finish_only_applies_to_a_running_run():
    store = InMemoryRunStore()
    run_id = store.enqueue("incident", "t1", {}, "acme")
    assert store.finish(run_id, "done", result={}) is False     # still queued
    store.claim("w1")
    assert store.finish(run_id, "done", result={"ok": 1}) is True and store.get(run_id)["status"] == "done"
    assert store.finish(run_id, "failed", error={}) is False    # already finished


# The Postgres store itself: needs the docker database (RUN_DB_TESTS=1), runs in a throwaway schema.
needs_db = pytest.mark.skipif(os.getenv("RUN_DB_TESTS") != "1", reason="set RUN_DB_TESTS=1 with the docker Postgres running")


@pytest.fixture
def pg_store():
    from helper.vector_database_helper_gemini import build_pg_connection
    schema = "runs_test_a14"
    with build_pg_connection(register_vec=False, db_target="docker") as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        conn.execute(f"CREATE SCHEMA {schema}")
        conn.commit()
    store = PostgresRunStore(f"{schema}.runs", "docker")
    store.setup()
    yield store
    with build_pg_connection(register_vec=False, db_target="docker") as conn:
        conn.execute(f"DROP SCHEMA {schema} CASCADE")
        conn.commit()


@needs_db
def test_postgres_store_lifecycle(pg_store):
    run_id = pg_store.enqueue("incident", "t1", {"symptom": "x"}, "acme")
    assert pg_store.get(run_id)["status"] == "queued"
    claimed = pg_store.claim("w1")
    assert claimed["run_id"] == run_id and claimed["status"] == "running" and claimed["attempts"] == 1 and claimed["worker_id"] == "w1"
    assert pg_store.claim("w2") is None
    assert pg_store.finish(run_id, "done", result={"a": 1}) is True
    assert pg_store.get(run_id)["result"] == {"a": 1} and pg_store.finish(run_id, "failed", error={}) is False


@needs_db
def test_postgres_store_hands_each_run_to_exactly_one_of_many_workers(pg_store):
    ids = {pg_store.enqueue("message", f"thread-{i}", {"text": "x"}, "acme") for i in range(12)}
    claimed, lock = [], threading.Lock()

    def work(name):
        while (run := pg_store.claim(name)) is not None:
            with lock:
                claimed.append(run["run_id"])

    threads = [threading.Thread(target=work, args=(f"w{i}",)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(claimed) == sorted(ids)      # every run once, none twice


@needs_db
def test_postgres_store_keeps_a_thread_to_one_run_at_a_time(pg_store):
    first = pg_store.enqueue("message", "t1", {}, "acme")
    second = pg_store.enqueue("message", "t1", {}, "acme")
    assert pg_store.claim("w1")["run_id"] == first
    assert pg_store.claim("w2") is None
    pg_store.finish(first, "done", result={})
    assert pg_store.claim("w2")["run_id"] == second


@needs_db
def test_postgres_store_cancel_heartbeat_release_and_watchdog(pg_store):
    queued = pg_store.enqueue("incident", "t1", {}, "acme")
    assert pg_store.request_cancel(queued) == "cancelled" and pg_store.claim("w1") is None

    running = pg_store.enqueue("incident", "t2", {}, "acme")
    pg_store.claim("w1")
    assert pg_store.heartbeat(running, "w1") == {"cancel_requested": False}
    assert pg_store.heartbeat(running, "w2") is None
    assert pg_store.request_cancel(running) == "running" and pg_store.heartbeat(running, "w1") == {"cancel_requested": True}
    assert pg_store.mark_cancelled(running, "w1") and pg_store.get(running)["status"] == "cancelled"

    handed_back = pg_store.enqueue("incident", "t3", {}, "acme")
    pg_store.claim("w1")
    assert pg_store.release(handed_back, "w1") and pg_store.get(handed_back)["attempts"] == 0
    assert pg_store.claim("w2")["run_id"] == handed_back
    assert pg_store.finish(handed_back, "done", result={}, worker_id="w1") is False    # w1 no longer owns it
    assert pg_store.finish(handed_back, "done", result={}, worker_id="w2") is True

    lost, hopeless = pg_store.enqueue("incident", "t4", {}, "acme"), pg_store.enqueue("incident", "t5", {}, "acme")
    pg_store.claim("w1"), pg_store.claim("w1")
    with pg_store._connect() as conn:
        conn.execute(f"UPDATE {pg_store.table} SET heartbeat_at = now() - interval '5 minutes', attempts = CASE WHEN run_id = %s THEN 3 ELSE attempts END "
                     f"WHERE run_id IN (%s, %s)", (hopeless, lost, hopeless))
        conn.commit()
    assert pg_store.requeue_stale(60, 3) == {"requeued": [lost], "failed": [hopeless]}
    assert pg_store.get(lost)["status"] == "queued" and pg_store.get(hopeless)["status"] == "failed"
    assert pg_store.requeue_stale(60, 3) == {"requeued": [], "failed": []}


@needs_db
def test_postgres_store_returns_the_first_run_for_a_repeated_idempotency_key(pg_store):
    first = pg_store.enqueue("incident", "t1", {"symptom": "a"}, "acme", idempotency_key="k1")
    assert pg_store.enqueue("incident", "t9", {"symptom": "other"}, "acme", idempotency_key="k1") == first
    other = pg_store.enqueue("incident", "t2", {}, "acme", idempotency_key="k2")
    no_key_a, no_key_b = pg_store.enqueue("incident", "t3", {}, "acme"), pg_store.enqueue("incident", "t4", {}, "acme")
    assert len({first, other, no_key_a, no_key_b}) == 4
    with pg_store._connect() as conn:
        assert conn.execute(f"SELECT count(*) FROM {pg_store.table}").fetchone()[0] == 4
