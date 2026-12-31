"""Repeat-safe runs (A16): a run killed part-way and continued by another worker gives one result, repeats no finished LLM
call and starts no second job. Real graph with the ticket, document and guidance steps on; fake search, gate and LLM."""
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
import vectordb_rag_troubleshooting as rag
from api import create_app
from checks import DocumentCheck, TicketCheck
from config import load_config
from helper.run_store import InMemoryRunStore, _now
from incident_agent_langgraph import build_incident_graph
from tests.test_document_check import PAGE, a_check
from tests.test_ticket_check import TICKET
from tests.test_run_control import FAST
from vectordb_rag_troubleshooting import to_relevance_check
from worker import Worker

CFG = load_config(environ={}, overrides=["checks.ask_version=false"])      # ticket and document checks on
SYMPTOM = "MySQL 8.0.36 replica lag keeps growing"


class Rig:
    def __init__(self, monkeypatch):
        from tests.test_ticket_check import a_check as a_ticket_check   # noqa: PLC0415
        self.calls = {"ticket": 0, "document": 0, "guidance": 0, "gate": 0}
        self.kill_before: str | None = None
        ticket_check, document_check = a_ticket_check(), a_check()

        def llm(prompt=None, **kwargs):
            schema = kwargs.get("response_schema")
            if schema is TicketCheck:
                self.calls["ticket"] += 1
                return ticket_check
            if schema is DocumentCheck:
                self.calls["document"] += 1
                return document_check
            self.calls["guidance"] += 1
            if self.kill_before == "guidance-after-call":
                self.kill_before = None
                raise SystemExit("killed while the guidance call was in flight")
            return "guidance"

        def gate(*a, **k):
            self.calls["gate"] += 1
            return to_relevance_check(True, tickets=["DBRE-9"], documents=["STD-REPL-01"])

        def sources(doc_ids, store):
            if self.kill_before == "lookup_sources":
                self.kill_before = None
                raise SystemExit("killed between steps")
            return []

        monkeypatch.setattr(rag, "query_candidates", lambda symptom, table_name, **kw: [PAGE] if table_name.endswith("documents") else [TICKET])
        monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
        monkeypatch.setattr(agent, "check_relevance", gate)
        monkeypatch.setattr(agent, "query_sources", sources)
        monkeypatch.setattr(agent, "call_llm", llm)
        self.graph = build_incident_graph(CFG, checkpointer=MemorySaver())
        self.store = InMemoryRunStore()
        self.dead, self.alive = Worker(self.store, CFG, self.graph, "dead", FAST), Worker(self.store, CFG, self.graph, "alive", FAST)

    def kill_then_recover(self, run_id):
        with pytest.raises(SystemExit):
            self.dead.process_one()
        assert self.store.get(run_id)["status"] == "running"       # nobody recorded anything: like kill -9
        self.store.rows[run_id]["heartbeat_at"] = _now() - timedelta(seconds=120)
        assert self.alive.watchdog()["requeued"] == [run_id]
        assert self.alive.process_one() is True


def test_killed_between_steps_the_run_repeats_no_finished_llm_call(monkeypatch):
    rig = Rig(monkeypatch)
    run_id = rig.store.enqueue("incident", "incident-k1", {"symptom": SYMPTOM}, "acme")
    rig.kill_before = "lookup_sources"           # the gate, ticket check and document check are done and saved; guidance has not started
    rig.kill_then_recover(run_id)
    done = rig.store.get(run_id)
    assert done["status"] == "done" and done["attempts"] == 2
    assert rig.calls == {"ticket": 1, "document": 1, "guidance": 1, "gate": 1}      # each exactly once
    assert "Ticket check for DBRE-9" in done["result"]["references"] and "Document check for STD-REPL-01" in done["result"]["references"]
    assert len(rig.store.rows) == 1                                                  # no second job


def test_the_continued_run_leaves_one_answer_in_the_conversation(monkeypatch):
    rig = Rig(monkeypatch)
    run_id = rig.store.enqueue("incident", "incident-k2", {"symptom": SYMPTOM}, "acme")
    rig.kill_before = "lookup_sources"
    rig.kill_then_recover(run_id)
    messages = rig.graph.get_state({"configurable": {"thread_id": "incident-k2"}}).values["messages"]
    assert len(messages) == 2 and messages[1].content == "guidance"                  # one question and one answer, not two of each


def test_a_call_in_flight_when_the_worker_dies_is_repeated_once(monkeypatch):
    """The one repeat we cannot avoid: the call that was running when the process died never returned, so its result is lost."""
    rig = Rig(monkeypatch)
    run_id = rig.store.enqueue("incident", "incident-k3", {"symptom": SYMPTOM}, "acme")
    rig.kill_before = "guidance-after-call"
    rig.kill_then_recover(run_id)
    assert rig.store.get(run_id)["status"] == "done"
    assert rig.calls["guidance"] == 2 and rig.calls["ticket"] == 1 and rig.calls["document"] == 1 and rig.calls["gate"] == 1


def test_a_second_recovery_does_not_start_the_run_again(monkeypatch):
    rig = Rig(monkeypatch)
    run_id = rig.store.enqueue("incident", "incident-k4", {"symptom": SYMPTOM}, "acme")
    rig.kill_before = "lookup_sources"
    rig.kill_then_recover(run_id)
    assert rig.alive.watchdog() == {"requeued": [], "failed": []} and rig.alive.process_one() is False
    assert rig.calls["guidance"] == 1


def test_a_retry_with_the_same_idempotency_key_returns_the_first_run(monkeypatch):
    rig = Rig(monkeypatch)
    with TestClient(create_app(cfg=CFG, graph=rig.graph, run_store=rig.store)) as client:
        headers = {"Idempotency-Key": "client-retry-1"}
        first = client.post("/incidents?mode=async", json={"symptom": SYMPTOM}, headers=headers).json()
        again = client.post("/incidents?mode=async", json={"symptom": SYMPTOM}, headers=headers).json()
        other = client.post("/incidents?mode=async", json={"symptom": SYMPTOM}, headers={"Idempotency-Key": "client-retry-2"}).json()
        plain = client.post("/incidents?mode=async", json={"symptom": SYMPTOM}).json()
        assert again == first and len({first["run_id"], other["run_id"], plain["run_id"]}) == 3
        assert len(rig.store.rows) == 3
