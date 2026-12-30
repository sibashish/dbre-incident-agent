"""The version step of the checked answer: found in Python, asked of the engineer only when missing or ambiguous.
Fake search, gate and LLM, MemorySaver; no database or network."""
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
import vectordb_rag_troubleshooting as rag
from api import create_app
from config import load_config
from incident_agent_langgraph import (
    answer_version_question,
    build_incident_graph,
    pending_question,
    resume_incident,
    run_incident,
    saved_question,
)
from vectordb_rag_troubleshooting import parse_version_answer, to_relevance_check

CFG = load_config(environ={}, overrides=["checks.ticket_check=false", "checks.document_check=false"])   # ask_version is on by default; the ticket check has its own tests


def _fake(monkeypatch, valid: bool = True) -> list[str]:
    llm_calls: list[str] = []
    hit = {"id": "DBRE-1", "title": "DBRE-1", "category": "", "content": "x", "metadata": {"jira_ref": "DBRE-1"}, "score": 1.0}
    monkeypatch.setattr(rag, "query_candidates", lambda symptom, table_name, **kwargs: [hit])
    monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(agent, "check_relevance", lambda *a, **k: to_relevance_check(valid, tickets=["DBRE-1"] if valid else []))
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [])
    monkeypatch.setattr(agent, "call_llm", lambda prompt, history=None, **kw: llm_calls.append(prompt) or "guidance")
    return llm_calls


def _graph(checkpointer=True):
    return build_incident_graph(CFG, checkpointer=MemorySaver() if checkpointer else None)


def test_a_version_in_the_symptom_is_not_asked_for(monkeypatch):
    _fake(monkeypatch)
    state = run_incident("MySQL 8.0.35 replica lag keeps growing", CFG, graph=_graph())
    assert pending_question(state) is None
    assert state["engine_version"] == "8.0.35" and "DBRE-1" in state["references"]


def test_a_missing_version_stops_before_section_1_and_resumes_with_the_answer(monkeypatch):
    llm_calls = _fake(monkeypatch)
    graph = _graph()
    state = run_incident("MySQL replica lag keeps growing", CFG, graph=graph, thread_id="t1")
    question = pending_question(state)
    assert question["needs_version"] and question["reason"] == "missing" and question["engine"] == "mysql"
    assert "references" not in state and llm_calls == []      # nothing generated while waiting
    assert saved_question(graph, "t1") == question            # a later request or session sees the same question

    done = resume_incident(graph, "t1", "8.0.36")
    assert pending_question(done) is None and saved_question(graph, "t1") is None
    assert done["engine_version"] == "8.0.36" and "DBRE-1" in done["references"] and len(llm_calls) == 1


def test_i_dont_know_is_a_valid_answer(monkeypatch):
    _fake(monkeypatch)
    graph = _graph()
    run_incident("PostgreSQL autovacuum is stuck", CFG, graph=graph, thread_id="t1")
    done = resume_incident(graph, "t1", "I don't know")
    assert done["engine_version"] is None and "DBRE-1" in done["references"]


def test_two_versions_in_the_symptom_are_asked_about(monkeypatch):
    _fake(monkeypatch)
    state = run_incident("primary MySQL 8.0.35, replica MySQL 5.7.44, lag growing", CFG, graph=_graph())
    assert pending_question(state)["reason"] == "ambiguous"


def test_without_a_checkpointer_it_never_asks(monkeypatch):
    _fake(monkeypatch)   # the evals run like this
    state = run_incident("MySQL replica lag keeps growing", CFG, graph=_graph(checkpointer=False))
    assert pending_question(state) is None and state["engine_version"] is None and "DBRE-1" in state["references"]


def test_the_setting_turns_the_question_off(monkeypatch):
    _fake(monkeypatch)
    cfg = load_config(environ={}, overrides=["checks.ask_version=false", "checks.ticket_check=false", "checks.document_check=false"])
    state = run_incident("MySQL replica lag keeps growing", cfg, graph=build_incident_graph(cfg, checkpointer=MemorySaver()))
    assert pending_question(state) is None and "DBRE-1" in state["references"]


def test_off_topic_symptoms_and_unchecked_engines_get_no_question(monkeypatch):
    _fake(monkeypatch, valid=False)
    off_topic = run_incident("MySQL, but what is the best pizza topping?", CFG, graph=_graph())
    assert pending_question(off_topic) is None and "rejection" in off_topic   # rejected by the gate first
    _fake(monkeypatch)
    redis = run_incident("Redis latency spikes", CFG, graph=_graph())
    assert pending_question(redis) is None and "engine_version" not in redis   # no version checks for Redis yet


def test_the_shell_asks_until_answered_and_treats_end_of_input_as_unknown(monkeypatch):
    _fake(monkeypatch)
    graph = _graph()
    pending = pending_question(run_incident("MySQL replica lag keeps growing", CFG, graph=graph, thread_id="t1"))
    asked: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        raise EOFError

    done = answer_version_question(graph, "t1", pending, ask=ask)
    assert len(asked) == 1 and "Which mysql version" in asked[0]
    assert done["engine_version"] is None and "DBRE-1" in done["references"]


def test_parse_version_answer():
    assert parse_version_answer("8.0.36") == "8.0.36"
    assert parse_version_answer("we run 16.2 on Aurora") == "16.2"
    assert parse_version_answer("I don't know") is None
    assert parse_version_answer("") is None and parse_version_answer(None) is None


def _client(monkeypatch) -> TestClient:
    _fake(monkeypatch)
    return TestClient(create_app(cfg=CFG, graph=_graph()))


def test_api_waits_for_the_version_then_completes(monkeypatch):
    with _client(monkeypatch) as client:
        created = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).json()
        assert created["needs_version"] is True and "mysql" in created["version_question"]
        assert created["references"] is None and created["guidance"] is None
        thread = created["thread_id"]

        assert client.get(f"/incidents/{thread}").json()["needs_version"] is True
        assert client.post(f"/incidents/{thread}/messages", json={"text": "hello"}).status_code == 409

        done = client.post(f"/incidents/{thread}/version", json={"version": "8.0.36"}).json()
        assert done["needs_version"] is False and "DBRE-1" in done["references"] and done["guidance"] == "guidance"
        assert client.post(f"/incidents/{thread}/messages", json={"text": "What next?"}).status_code == 200
        assert client.post(f"/incidents/{thread}/version", json={"version": "8.0.36"}).status_code == 409   # nothing left to answer


def test_api_version_for_an_unknown_thread_is_404(monkeypatch):
    with _client(monkeypatch) as client:
        assert client.post("/incidents/incident-nope/version", json={"version": "8.0"}).status_code == 404
