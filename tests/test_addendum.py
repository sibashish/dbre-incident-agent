"""The addendum: approved records that were not checked, one line each, paged with /more. No LLM for the listing."""
from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
import vectordb_rag_troubleshooting as rag
from addendum import compose_addendum, compose_addendum_page, to_addendum_row
from checks import Evidence, TicketCheck
from config import load_config
from incident_agent_langgraph import build_incident_graph, run_command, run_incident
from vectordb_rag_troubleshooting import to_relevance_check


def ticket(n: int, status="Resolved") -> dict:
    return {"id": f"DBRE-{n}", "title": f"DBRE-{n}: lag case {n}", "category": "", "score": 1.0, "content": f"lag fix {n}",
            "metadata": {"jira_ref": f"DBRE-{n}", "status": status, "last_updated": f"2026-0{n}-01", "jira_url": f"https://jira.example/DBRE-{n}"}}


ROWS = [to_addendum_row(ticket(n)) for n in range(2, 8)]


def test_a_row_has_the_id_title_status_date_and_link():
    assert ROWS[0] == {"id": "DBRE-2", "title": "DBRE-2: lag case 2", "status": "Resolved", "last_updated": "2026-02-01",
                       "link": "https://jira.example/DBRE-2"}


def test_pages_show_page_size_rows_and_a_hint_until_the_last_page():
    first = compose_addendum_page(ROWS, 0, 4)
    assert first.count("not checked") == 4 and "+2 more: /more" in first and "DBRE-5" in first and "DBRE-6" not in first
    last = compose_addendum_page(ROWS, 4, 4)
    assert last.count("not checked") == 2 and "more:" not in last
    assert compose_addendum_page(ROWS, 6, 4) == "" and compose_addendum([], 0, 3) == ""


def _graph(monkeypatch, overrides=()):
    tickets = [ticket(n) for n in range(1, 6)]
    check = TicketCheck(verdict="confirmed_fix", problem="p", resolution="r", notes=[],
                        evidence=[Evidence(date="2026-01-01", quote="lag fix 1")])

    def llm(prompt=None, **kwargs):
        return check if kwargs.get("response_schema") is TicketCheck else "guidance"
    monkeypatch.setattr(rag, "query_candidates", lambda symptom, table_name, **kwargs: tickets)
    monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(agent, "check_relevance", lambda *a, **k: to_relevance_check(True, tickets=[t["id"] for t in tickets]))
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [])
    monkeypatch.setattr(agent, "call_llm", llm)
    cfg = load_config(environ={}, overrides=["checks.ask_version=false", "checks.document_check=false", "retrieval.tickets.top_k=5", *overrides])
    return cfg, build_incident_graph(cfg, checkpointer=MemorySaver())


def test_section_1_shows_the_checked_ticket_in_full_and_lists_the_rest(monkeypatch):
    cfg, graph = _graph(monkeypatch)
    state = run_incident("MySQL 8.0.36 replica lag", cfg, graph=graph)
    refs = state["references"]
    assert "Ticket DBRE-1" in refs and "lag fix 1" in refs                      # the checked ticket, as stored
    assert "Ticket DBRE-2" not in refs and "DBRE-2 | Resolved" in refs           # the others: one line each
    assert refs.count("| not checked") == 3 and "+1 more: /more" in refs          # page_size 3, four rows
    assert state["addendum_shown"] == 3 and len(state["addendum"]) == 4


def test_more_pages_through_the_rest_and_then_says_there_is_no_more(monkeypatch):
    cfg, graph = _graph(monkeypatch)
    state = run_incident("MySQL 8.0.36 replica lag", cfg, graph=graph, thread_id="t1")
    action, output = run_command(graph, "t1", cfg, "/more")
    assert action == "continue" and "DBRE-5 |" in output and "DBRE-4" not in output and "more:" not in output
    assert run_command(graph, "t1", cfg, "/more")[1] == "No more related records."


def test_without_a_ticket_check_every_approved_ticket_is_shown_in_full_as_before(monkeypatch):
    cfg, graph = _graph(monkeypatch, ["checks.ticket_check=false"])
    state = run_incident("MySQL 8.0.36 replica lag", cfg, graph=graph, thread_id="t2")
    assert all(f"Ticket DBRE-{n}" in state["references"] for n in range(1, 6)) and state["addendum"] == []
    assert run_command(graph, "t2", cfg, "/more")[1] == "No more related records."
