"""The HTTP API around the incident graph; fake search, gate and LLM, MemorySaver, no database or network."""
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
import vectordb_rag_troubleshooting as rag
from api import create_app
from config import load_config
from incident_agent_langgraph import build_incident_graph
from vectordb_rag_troubleshooting import to_relevance_check

CFG = load_config(environ={}, overrides=["checks.ask_version=false", "checks.ticket_check=false", "checks.document_check=false"])   # the version question has its own tests


def _hit(hit_id: str) -> dict:
    return {"id": hit_id, "title": hit_id, "category": "", "content": hit_id, "metadata": {"jira_ref": hit_id}, "score": 1.0}


def _fake(monkeypatch, valid: bool, llm_calls: list[str]):
    monkeypatch.setattr(rag, "query_candidates", lambda symptom, table_name, **kwargs: [_hit("DBRE-1")])
    monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(agent, "check_relevance", lambda *a, **k: to_relevance_check(valid, tickets=["DBRE-1"] if valid else []))
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [{"doc_id": d, "owner": "Core DBRE"} for d in doc_ids])

    def fake_llm(prompt, history=None, **kwargs):
        llm_calls.append(prompt)
        return f"reply {len(llm_calls)}"

    monkeypatch.setattr(agent, "call_llm", fake_llm)


def _client(monkeypatch, valid: bool = True, llm_calls: list[str] | None = None) -> TestClient:
    _fake(monkeypatch, valid, [] if llm_calls is None else llm_calls)
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    return TestClient(create_app(cfg=CFG, graph=graph))


def test_incident_then_follow_up_on_the_same_thread(monkeypatch):
    llm_calls: list[str] = []
    with _client(monkeypatch, llm_calls=llm_calls) as client:
        created = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"})
        assert created.status_code == 201
        body = created.json()
        assert body["is_incident"] is True and "DBRE-1" in body["references"] and body["guidance"] == "reply 1"

        reply = client.post(f"/incidents/{body['thread_id']}/messages", json={"text": "What should I check first?"})
        assert reply.status_code == 200 and reply.json()["reply"] == "reply 2"

        saved = client.get(f"/incidents/{body['thread_id']}").json()
        assert saved["references"] == body["references"]


def test_slash_command_runs_without_the_llm(monkeypatch):
    llm_calls: list[str] = []
    with _client(monkeypatch, llm_calls=llm_calls) as client:
        thread_id = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).json()["thread_id"]
        reply = client.post(f"/incidents/{thread_id}/messages", json={"text": "/sources"})
        assert reply.status_code == 200 and "DBRE-1" in reply.json()["reply"]
        assert len(llm_calls) == 1   # only the guidance call


def test_unknown_thread_is_404(monkeypatch):
    with _client(monkeypatch) as client:
        assert client.get("/incidents/incident-nope").status_code == 404
        assert client.post("/incidents/incident-nope/messages", json={"text": "hello"}).status_code == 404


def test_off_topic_symptom_has_no_follow_up(monkeypatch):
    with _client(monkeypatch, valid=False) as client:
        created = client.post("/incidents", json={"symptom": "What is the best pizza topping?"})
        body = created.json()
        assert created.status_code == 201 and body["is_incident"] is False and body["rejection"]
        assert client.post(f"/incidents/{body['thread_id']}/messages", json={"text": "hello"}).status_code == 409


def test_cli_only_commands_are_rejected(monkeypatch):
    with _client(monkeypatch) as client:
        thread_id = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).json()["thread_id"]
        assert client.post(f"/incidents/{thread_id}/messages", json={"text": "/new"}).status_code == 400
        assert client.post(f"/incidents/{thread_id}/messages", json={"text": "exit"}).status_code == 400


def test_bad_bodies_are_422(monkeypatch):
    with _client(monkeypatch) as client:
        assert client.post("/incidents", json={"symptom": ""}).status_code == 422
        assert client.post("/incidents", json={"symptom": "x" * 5000}).status_code == 422
        assert client.post("/incidents", json={}).status_code == 422


def test_api_key_is_required_only_when_set(monkeypatch):
    with _client(monkeypatch) as client:
        monkeypatch.delenv("INCIDENT_API_KEY", raising=False)
        assert client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).status_code == 201
        monkeypatch.setenv("INCIDENT_API_KEY", "secret")
        assert client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}).status_code == 401
        wrong = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}, headers={"X-API-Key": "nope"})
        assert wrong.status_code == 401
        right = client.post("/incidents", json={"symptom": "MySQL replica lag keeps growing"}, headers={"X-API-Key": "secret"})
        assert right.status_code == 201
        assert client.get("/healthz").status_code == 200   # the health check stays open for the load balancer
