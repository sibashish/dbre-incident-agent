"""The graph fans out one search per source and merges them; no database, embeddings or LLM calls."""
import incident_agent_langgraph as agent
from config import load_config
from incident_agent_langgraph import SearchSource, build_incident_graph, merge_hits
from vectordb_rag_troubleshooting import RelevanceCheck

CFG = load_config(environ={})


def _hit(hit_id: str) -> dict:
    return {"id": hit_id, "title": hit_id, "category": "", "content": hit_id, "metadata": {"jira_ref": hit_id}, "score": 1.0}


def _fake(monkeypatch, calls: list[str]):
    def fake_query(symptom, table_name, **kwargs):
        calls.append(table_name)
        return [_hit(table_name)]

    monkeypatch.setattr(agent, "query_candidates", fake_query)
    monkeypatch.setattr(agent, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(
        agent,
        "check_relevance",
        lambda *a, **k: RelevanceCheck(is_valid_db_issue=False, relevant_standard_id=None, relevant_jira_ids=[]),
    )


def test_merge_hits_keeps_both_branches():
    assert merge_hits({"tickets": [1]}, {"documents": [2]}) == {"tickets": [1], "documents": [2]}


def test_each_source_is_searched_and_joined(monkeypatch):
    calls: list[str] = []
    _fake(monkeypatch, calls)
    state = build_incident_graph(CFG, with_guidance=False).invoke({"symptom": "MySQL replica lag keeps growing"})
    assert sorted(calls) == sorted([CFG.store.tickets_table, CFG.store.documents_table])
    assert state["ticket_hits"][0]["id"] == CFG.store.tickets_table
    assert state["document_hits"][0]["id"] == CFG.store.documents_table


def test_extra_source_needs_no_graph_change(monkeypatch):
    calls: list[str] = []
    _fake(monkeypatch, calls)
    scans = SearchSource("scans", "kb_scans", "dense", top_k=3)
    graph = build_incident_graph(CFG, with_guidance=False, sources=[*agent.search_sources(CFG), scans])
    state = graph.invoke({"symptom": "MySQL replica lag keeps growing"})
    assert "kb_scans" in calls
    assert set(state["hits"]) == {"tickets", "documents", "scans"}
