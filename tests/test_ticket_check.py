"""The ticket check: code around one LLM call. The LLM is a fake that returns a canned TicketCheck."""
from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
import vectordb_rag_troubleshooting as rag
from checks import Evidence, TicketCheck, TicketNote
from config import load_config
from incident_agent_langgraph import build_incident_graph, run_incident
from ticket_check import (build_ticket_check_prompt, check_ticket, compose_ticket_check, differs_by_release,
                          is_quoted, mentioned_version, version_mismatch_note)
from vectordb_rag_troubleshooting import to_relevance_check

TICKET = {
    "id": "DBRE-9", "title": "DBRE-9: Aurora MySQL 5.7 replica lag", "category": "", "score": 1.0,
    "content": "Replica lag on MySQL 5.7 after a big batch. Set slave_parallel_workers=8.",
    "metadata": {"jira_ref": "DBRE-9", "status": "Resolved", "resolution": "Fixed", "engine": "Aurora MySQL 5.7",
                 "comments": ["2026-06-09 oncall: raised slave_parallel_workers to 8.",
                              "2026-06-12 oncall: lag back under 1s. Resolving.",
                              "2026-06-20 app-team: the lag is back after the weekend batch."]},
}


def fake_llm(check: TicketCheck):
    calls = []

    def llm(prompt=None, **kwargs):
        calls.append({"prompt": prompt, **kwargs})
        return check if kwargs.get("response_schema") is TicketCheck else "guidance"   # the guidance node uses the same name
    llm.calls = calls
    return llm


def a_check(verdict="confirmed_fix", evidence=None, notes=None):
    return TicketCheck(verdict=verdict, problem="Replica lag after a batch.", resolution="slave_parallel_workers=8",
                       evidence=evidence if evidence is not None else [Evidence(date="2026-06-12", quote="lag back under 1s")],
                       notes=notes or [])


def test_quotes_are_matched_ignoring_case_and_line_breaks():
    assert is_quoted("Lag BACK under\n1s", "x lag back under 1s. y")
    assert not is_quoted("the lag was never fixed", "lag back under 1s") and not is_quoted("  ", "anything")


def test_the_prompt_marks_the_ticket_as_data_and_carries_comments_and_version():
    prompt = build_ticket_check_prompt("replica lag", "mysql", "8.0.36", TICKET)
    assert "<stored_records>" in prompt and "the lag is back after the weekend batch" in prompt
    assert "Version: 8.0.36" in prompt and "reopened" in prompt


def test_unquoted_evidence_and_notes_are_dropped_and_an_unsupported_confirmed_fix_becomes_unclear():
    made_up = TicketNote(type="possible_typo", quote="innodb_buffer_pool_sze", problem="p", severity="low", basis="model_knowledge")
    result = check_ticket(TICKET, "lag", "mysql", None, "claude",
                          llm=fake_llm(a_check(evidence=[Evidence(date="2026-06-12", quote="invented sentence")], notes=[made_up])))
    assert result.verdict == "unclear" and result.evidence == [] and result.notes == []


def test_a_reopened_verdict_and_real_evidence_pass_through_and_hide_the_resolution():
    result = check_ticket(TICKET, "lag", "mysql", None, "claude", llm=fake_llm(a_check(
        "reopened", [Evidence(date="2026-06-20", quote="the lag is back after the weekend batch")])))
    assert result.verdict == "reopened" and len(result.evidence) == 1 and result.shown_resolution() is None


def test_the_version_mismatch_note_is_added_by_code_when_releases_differ():
    note = version_mismatch_note(TICKET, "mysql", "8.0.36")
    assert note and note.type == "version_mismatch" and "5.7" in note.problem and is_quoted(note.quote, TICKET["content"])
    assert version_mismatch_note(TICKET, "mysql", "5.7.44") is None and version_mismatch_note(TICKET, "mysql", None) is None
    assert differs_by_release("5.7.44", "8.0.36") and not differs_by_release("8", "8.0.36") and not differs_by_release("8.0", "8.0.5")
    result = check_ticket(TICKET, "lag", "mysql", "8.0.36", "claude", llm=fake_llm(a_check()))
    assert [n.type for n in result.notes] == ["version_mismatch"]


def test_two_versions_in_the_ticket_give_no_code_note():
    ticket = {**TICKET, "content": "Upgrade from MySQL 5.7 to MySQL 8.0 broke replication."}
    assert mentioned_version(ticket["content"], "mysql") is None
    assert version_mismatch_note({**ticket, "metadata": {}}, "mysql", "8.0.36") is None


def test_the_display_shows_the_resolution_only_for_a_confirmed_fix():
    confirmed = compose_ticket_check("DBRE-9", a_check())
    assert "confirmed fix" in confirmed and "Resolution: slave_parallel_workers=8" in confirmed and "WARNING" not in confirmed
    reopened = compose_ticket_check("DBRE-9", a_check("reopened", notes=[TicketNote(
        type="destructive_step", quote="RESET MASTER", problem="loses binlogs", severity="low", basis="model_knowledge")]))
    assert "Resolution:" not in reopened and "WARNING: the fix is not confirmed" in reopened
    assert "!! [low] destructive_step" in reopened and "from model knowledge" in reopened and "Please verify these items" in reopened
    assert "Notes for the engineer" not in confirmed


def _graph(monkeypatch, llm, overrides=()):
    hit = {**TICKET, "id": "DBRE-9"}
    monkeypatch.setattr(rag, "query_candidates", lambda symptom, table_name, **kwargs: [hit])
    monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(agent, "check_relevance", lambda *a, **k: to_relevance_check(True, tickets=["DBRE-9"]))
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [])
    monkeypatch.setattr(agent, "call_llm", llm)
    cfg = load_config(environ={}, overrides=["checks.ask_version=false", *overrides])
    return cfg, build_incident_graph(cfg, checkpointer=MemorySaver())


def test_the_graph_appends_the_check_below_section_1(monkeypatch):
    llm = fake_llm(a_check("reopened", [Evidence(date="2026-06-20", quote="the lag is back after the weekend batch")]))
    cfg, graph = _graph(monkeypatch, llm)
    state = run_incident("MySQL 8.0.36 replica lag keeps growing", cfg, graph=graph)
    assert state["ticket_check"].verdict == "reopened" and state["ticket_check_id"] == "DBRE-9"
    assert "Ticket DBRE-9" in state["references"] and "Ticket check for DBRE-9: reopened" in state["references"]
    assert any(n.type == "version_mismatch" for n in state["ticket_check"].notes)


def test_a_failing_or_disabled_check_leaves_section_1_as_it_was(monkeypatch):
    def failing(prompt=None, **kwargs):
        if kwargs.get("response_schema") is TicketCheck:
            raise RuntimeError("provider down")
        return "guidance"
    cfg, graph = _graph(monkeypatch, failing)
    state = run_incident("MySQL 8.0.36 replica lag keeps growing", cfg, graph=graph)
    assert "ticket_check" not in state and "Ticket DBRE-9" in state["references"] and "Ticket check" not in state["references"]
    llm = fake_llm(a_check())
    cfg, graph = _graph(monkeypatch, llm, ["checks.ticket_check=false"])
    run_incident("MySQL 8.0.36 replica lag keeps growing", cfg, graph=graph)
    assert [c for c in llm.calls if c.get("response_schema") is TicketCheck] == []
