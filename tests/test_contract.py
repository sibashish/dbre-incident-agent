"""The API contract (A8): the boxes, the checkbox choices, one endpoint per box, the AI answer. Fake search, gate and LLM."""
from dataclasses import replace

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
import vectordb_rag_troubleshooting as rag
from api import create_app
from config import load_config
from incident_agent_langgraph import build_incident_graph
from vectordb_rag_troubleshooting import to_relevance_check

CFG = load_config(environ={}, overrides=["checks.ask_version=false", "checks.ticket_check=false", "checks.document_check=false"])


def _client(monkeypatch, approve=("DBRE-1",)):
    searched_tables = []
    voice = replace(agent.search_sources(CFG)[0], name="voice_notes", table="kb_voice_notes", id_key="note_id", heading="Voice notes", optional=True)
    sources = [*agent.search_sources(CFG), voice]

    def candidates(symptom, table_name, **kwargs):
        searched_tables.append(table_name)
        if table_name == "kb_voice_notes":
            return [{"id": "n1", "title": "Note", "category": "", "content": "spoken", "metadata": {"note_id": "n1"}, "score": 1.0}]
        return [{"id": "DBRE-1", "title": "DBRE-1: lag", "category": "", "content": "fix it",
                 "metadata": {"jira_ref": "DBRE-1", "status": "Resolved", "last_updated": "2026-12-01", "jira_url": "https://x/DBRE-1"}, "score": 1.0}]

    def gate(symptom, sources, **kwargs):
        approvals = {"tickets": list(approve)}
        if any(s.name == "voice_notes" for s in sources):
            approvals["voice_notes"] = ["n1"]
        return to_relevance_check(True, **approvals)
    monkeypatch.setattr(rag, "query_candidates", candidates)
    monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(agent, "check_relevance", gate)
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [{"doc_id": "acme:jira:DBRE-1", "owner": "Core DBRE"}])
    monkeypatch.setattr(agent, "call_llm", lambda prompt, history=None, **kw: "the ai answer")
    monkeypatch.setattr("contract.search_sources", lambda cfg: sources)
    graph = build_incident_graph(CFG, checkpointer=MemorySaver(), sources=sources)
    return TestClient(create_app(cfg=CFG, graph=graph)), searched_tables


def test_sources_lists_the_boxes_and_which_have_a_checkbox(monkeypatch):
    client, _ = _client(monkeypatch)
    with client:
        listed = {s["name"]: s for s in client.get("/sources").json()["sources"]}
    assert listed["tickets"]["always_searched"] is True and listed["documents"]["always_searched"] is True
    assert listed["voice_notes"] == {"name": "voice_notes", "label": "Voice notes", "always_searched": False}


def test_an_unticked_box_is_not_searched_and_says_so(monkeypatch):
    client, tables = _client(monkeypatch)
    with client:
        thread = client.post("/incidents", json={"symptom": "MySQL replica lag"}).json()["thread_id"]
        voice = client.get(f"/incidents/{thread}/boxes/voice_notes").json()
        tickets = client.get(f"/incidents/{thread}/boxes/tickets").json()
        answer = client.get(f"/incidents/{thread}/answer").json()
    assert "kb_voice_notes" not in tables
    assert voice["state"] == "not_searched" and voice["items"] == []
    assert tickets["state"] == "found" and tickets["label"] == "Jira Runbooks"
    item = tickets["items"][0]
    assert item["id"] == "DBRE-1" and item["link"] == "https://x/DBRE-1" and item["owner"] == "Core DBRE" and item["text"] == "fix it"
    assert answer["guidance"] == "the ai answer" and answer["searched"] == ["tickets", "documents"]


def test_a_ticked_box_is_searched_and_the_choice_is_recorded(monkeypatch):
    client, tables = _client(monkeypatch)
    with client:
        thread = client.post("/incidents", json={"symptom": "MySQL replica lag", "sources": ["voice_notes"]}).json()["thread_id"]
        voice = client.get(f"/incidents/{thread}/boxes/voice_notes").json()
        answer = client.get(f"/incidents/{thread}/answer").json()
    assert "kb_voice_notes" in tables and voice["state"] == "found" and voice["items"][0]["id"] == "n1"
    assert answer["searched"] == ["tickets", "documents", "voice_notes"]


def test_a_searched_box_with_nothing_approved_is_empty_not_unsearched(monkeypatch):
    client, _ = _client(monkeypatch, approve=())
    with client:
        thread = client.post("/incidents", json={"symptom": "MySQL replica lag"}).json()["thread_id"]
        assert client.get(f"/incidents/{thread}/boxes/tickets").json()["state"] == "empty"


def test_bad_choices_and_unknown_boxes_are_refused(monkeypatch):
    client, _ = _client(monkeypatch)
    with client:
        assert client.post("/incidents", json={"symptom": "MySQL replica lag", "sources": ["tickets"]}).status_code == 422   # no checkbox
        assert client.post("/incidents", json={"symptom": "MySQL replica lag", "sources": ["nope"]}).status_code == 422
        thread = client.post("/incidents", json={"symptom": "MySQL replica lag"}).json()["thread_id"]
        assert client.get(f"/incidents/{thread}/boxes/nope").status_code == 404
        assert client.get("/incidents/incident-missing/boxes/tickets").status_code == 404
        assert client.get("/incidents/incident-missing/answer").status_code == 404
