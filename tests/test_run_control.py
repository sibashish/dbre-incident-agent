"""Cancel, SIGTERM drain, heartbeat and the watchdog (A15), on a real graph with fake search, gate and LLM."""
import time
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
from api import create_app
from helper.run_store import InMemoryRunStore, _now
from incident_agent_langgraph import build_incident_graph
from tests.test_api import CFG, _fake
from vectordb_rag_troubleshooting import to_relevance_check
from worker import Worker

FAST = CFG.runs.model_copy(update={"heartbeat_seconds": 0.01, "poll_seconds": 0, "watchdog_seconds": 0, "stale_after_seconds": 30, "max_attempts": 3})


class Setup:
    def __init__(self, monkeypatch):
        self.llm_calls, self.gate_calls = [], []
        _fake(monkeypatch, True, self.llm_calls)
        self.monkeypatch = monkeypatch
        self.graph = build_incident_graph(CFG, checkpointer=MemorySaver())
        self.store = InMemoryRunStore()
        self.workers = {}

    def worker(self, name="w1") -> Worker:
        self.workers[name] = self.workers.get(name) or Worker(self.store, CFG, self.graph, name, FAST)
        return self.workers[name]

    def on_gate(self, hook):
        """Runs `hook()` inside the gate step, then answers as the fake gate does."""
        def gate(*a, **k):
            self.gate_calls.append(1)
            hook()
            return to_relevance_check(True, tickets=["DBRE-1"])
        self.monkeypatch.setattr(agent, "check_relevance", gate)

    def on_llm(self, hook):
        def llm(prompt, history=None, **kwargs):
            self.llm_calls.append(prompt)
            hook()
            return f"reply {len(self.llm_calls)}"
        self.monkeypatch.setattr(agent, "call_llm", llm)


def wait_for_drain(worker):
    deadline = time.monotonic() + 3
    while not worker._control.drain_requested and time.monotonic() < deadline:
        time.sleep(0.005)
    assert worker._control.drain_requested, "the heartbeat never delivered the cancel"


# ---- the store -------------------------------------------------------------------------------------------------

def test_cancelling_a_queued_run_is_immediate_and_a_running_one_gets_a_flag():
    store = InMemoryRunStore()
    queued = store.enqueue("incident", "t1", {}, "acme")
    assert store.request_cancel(queued) == "cancelled" and store.claim("w1") is None
    running = store.enqueue("incident", "t2", {}, "acme")
    store.claim("w1")
    assert store.request_cancel(running) == "running"
    assert store.heartbeat(running, "w1") == {"cancel_requested": True}
    assert store.request_cancel("run-nope") is None


def test_a_finished_run_cannot_be_cancelled_and_a_foreign_worker_cannot_finish_or_beat():
    store = InMemoryRunStore()
    run_id = store.enqueue("incident", "t1", {}, "acme")
    store.claim("w1")
    assert store.heartbeat(run_id, "w2") is None and store.finish(run_id, "done", result={}, worker_id="w2") is False
    assert store.finish(run_id, "done", result={}, worker_id="w1") is True
    assert store.request_cancel(run_id) == "done" and store.get(run_id)["cancel_requested"] is False


def test_release_hands_a_run_back_without_using_an_attempt():
    store = InMemoryRunStore()
    run_id = store.enqueue("incident", "t1", {}, "acme")
    store.claim("w1")
    assert store.release(run_id, "w1") and store.get(run_id)["status"] == "queued" and store.get(run_id)["attempts"] == 0
    assert store.release(run_id, "w1") is False


def test_the_watchdog_requeues_a_silent_run_and_gives_up_after_max_attempts():
    store = InMemoryRunStore()
    first, second = store.enqueue("incident", "t1", {}, "acme"), store.enqueue("incident", "t2", {}, "acme")
    store.claim("w1"), store.claim("w1")
    store.rows[second]["attempts"] = 3
    for row in store.rows.values():
        row["heartbeat_at"] = _now() - timedelta(seconds=120)
    lost = store.requeue_stale(60, 3)
    assert lost == {"requeued": [first], "failed": [second]}
    assert store.get(first)["status"] == "queued" and store.get(second)["status"] == "failed"
    assert "giving up" in store.get(second)["error"]["detail"]


def test_a_run_with_a_fresh_heartbeat_is_left_alone():
    store = InMemoryRunStore()
    store.enqueue("incident", "t1", {}, "acme")
    store.claim("w1")
    assert store.requeue_stale(60, 3) == {"requeued": [], "failed": []}


# ---- the worker on a real graph --------------------------------------------------------------------------------

def test_a_cancel_request_stops_the_run_at_the_next_step_and_the_run_ends_cancelled(monkeypatch):
    s = Setup(monkeypatch)
    worker = s.worker()
    run_id = s.store.enqueue("incident", "incident-c1", {"symptom": "MySQL replica lag keeps growing"}, "acme")
    s.on_gate(lambda: (s.store.request_cancel(run_id), wait_for_drain(worker)))
    assert worker.process_one() is True
    assert s.store.get(run_id)["status"] == "cancelled"
    assert s.llm_calls == []                      # the guidance step never ran


def test_a_cancelled_run_does_not_leak_its_steps_into_the_next_run_on_the_thread(monkeypatch):
    s = Setup(monkeypatch)
    worker = s.worker()
    thread = "incident-c2"
    cancelled = s.store.enqueue("incident", thread, {"symptom": "MySQL replica lag keeps growing"}, "acme")
    s.on_gate(lambda: (s.store.request_cancel(cancelled), wait_for_drain(worker)))
    worker.process_one()
    assert s.store.get(cancelled)["status"] == "cancelled"
    gate_calls = len(s.gate_calls)
    s.on_gate(lambda: None)
    asked = s.store.enqueue("message", thread, {"text": "any update?"}, "acme")     # steps of the cancelled run are still pending on the thread
    worker.process_one()
    assert s.store.get(asked)["status"] == "done"
    assert len(s.gate_calls) == gate_calls and s.llm_calls == ["any update?"]   # only the new question ran, not the cancelled incident's guidance


def test_sigterm_hands_the_run_back_and_another_worker_continues_from_the_checkpoint(monkeypatch):
    s = Setup(monkeypatch)
    first, second = s.worker("w1"), s.worker("w2")
    run_id = s.store.enqueue("incident", "incident-s1", {"symptom": "MySQL replica lag keeps growing"}, "acme")
    s.on_gate(first.stop)                          # SIGTERM arrives while the gate step runs
    assert first.process_one() is True
    row = s.store.get(run_id)
    assert row["status"] == "queued" and row["attempts"] == 0 and first.stopping.is_set()
    assert s.llm_calls == []                       # stopped before the guidance step
    assert second.process_one() is True
    done = s.store.get(run_id)
    assert done["status"] == "done" and "DBRE-1" in done["result"]["references"]
    assert len(s.gate_calls) == 1                  # the gate was not run again: the second worker continued
    assert len(s.llm_calls) == 1                   # and the guidance call happened once


def test_a_stopping_worker_claims_nothing_more(monkeypatch):
    s = Setup(monkeypatch)
    worker = s.worker()
    s.store.enqueue("incident", "incident-s2", {"symptom": "MySQL replica lag keeps growing"}, "acme")
    worker.stop()
    assert worker.run() == 0 and s.store.claim("w9")["status"] == "running"


def test_a_worker_that_dies_mid_run_is_recovered_by_the_watchdog_from_the_checkpoint(monkeypatch):
    s = Setup(monkeypatch)
    dead, alive = s.worker("dead"), s.worker("alive")
    run_id = s.store.enqueue("incident", "incident-d1", {"symptom": "MySQL replica lag keeps growing"}, "acme")

    def die():
        raise SystemExit("killed")                 # not an Exception: the worker cannot record anything, as in a kill -9
    s.on_llm(die)
    with pytest.raises(SystemExit):
        dead.process_one()
    assert s.store.get(run_id)["status"] == "running"
    s.on_llm(lambda: None)
    assert alive.process_one() is False            # nothing queued: the dead worker still looks alive
    s.store.rows[run_id]["heartbeat_at"] = _now() - timedelta(seconds=120)
    assert alive.watchdog()["requeued"] == [run_id]
    gate_calls_before = len(s.gate_calls)
    assert alive.process_one() is True
    done = s.store.get(run_id)
    assert done["status"] == "done" and done["attempts"] == 2
    assert len(s.gate_calls) == gate_calls_before  # steps before the crash were not run again


def test_a_heartbeat_keeps_a_long_run_from_looking_lost(monkeypatch):
    s = Setup(monkeypatch)
    worker = s.worker()
    run_id = s.store.enqueue("incident", "incident-h1", {"symptom": "MySQL replica lag keeps growing"}, "acme")
    seen = []
    s.store.rows[run_id]["heartbeat_at"] = None

    def slow():
        time.sleep(0.1)
        seen.append(s.store.get(run_id)["heartbeat_at"])
    s.on_llm(slow)
    worker.process_one()
    assert s.store.get(run_id)["status"] == "done" and seen[0] is not None and seen[0] > s.store.get(run_id)["created_at"]


# ---- the API ---------------------------------------------------------------------------------------------------

def test_the_cancel_endpoint(monkeypatch):
    s = Setup(monkeypatch)
    with TestClient(create_app(cfg=CFG, graph=s.graph, run_store=s.store)) as client:
        queued = client.post("/incidents?mode=async", json={"symptom": "MySQL replica lag keeps growing"}).json()["run_id"]
        cancelled = client.post(f"/runs/{queued}/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
        assert s.worker().process_one() is False   # nothing left to run
        finished = client.post("/incidents?mode=async", json={"symptom": "MySQL replica lag keeps growing"}).json()["run_id"]
        s.worker().process_one()
        assert client.post(f"/runs/{finished}/cancel").status_code == 409
        assert client.post("/runs/run-nope/cancel").status_code == 404
