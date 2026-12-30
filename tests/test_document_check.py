"""The document check: code around one LLM call. The LLM is a fake that returns a canned DocumentCheck."""
from datetime import date

from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
import vectordb_rag_troubleshooting as rag
from checks import DocumentCheck, DocumentNote, FlaggedStep
from config import load_config
from document_check import build_document_check_prompt, check_document, code_notes, compose_document_check
from incident_agent_langgraph import build_incident_graph, run_incident
from vectordb_rag_troubleshooting import to_relevance_check

PAGE = {
    "id": "STD-REPL-01", "title": "Replication lag standard", "category": "standard", "score": 1.0,
    "content": "STD-REPL-01: Replication lag standard\nHow to diagnose: run SHOW SLAVE STATUS and read Seconds_Behind_Master.\n"
               "Implementation: STOP SLAVE; then raise slave_parallel_workers to 8.",
    "metadata": {"standard_id": "STD-REPL-01", "owner": "Core DBRE", "last_updated": "2026-03-01", "escalation": "#dbre-oncall"},
}
TODAY = date(2026, 12, 29)


def fake_llm(check):
    calls = []

    def llm(prompt=None, **kwargs):
        calls.append({"prompt": prompt, **kwargs})
        return check if kwargs.get("response_schema") is DocumentCheck else "guidance"
    llm.calls = calls
    return llm


def a_check(verdict="outdated_for_version", flagged=None, holds=None, notes=None):
    flagged = [FlaggedStep(original="SHOW SLAVE STATUS", corrected="SHOW REPLICA STATUS", reason="renamed in 8.0.22")] if flagged is None else flagged
    return DocumentCheck(verdict=verdict, steps_that_hold=holds or [], flagged_steps=flagged, notes=notes or [])


def run(check, version="8.0.36", page=PAGE, **kwargs):
    llm = fake_llm(check)
    return check_document(page, "replica lag", "mysql", version, "claude", llm=llm, today=TODAY, **kwargs), llm


def test_the_prompt_marks_the_page_as_data_and_carries_the_version_and_escalation():
    prompt = build_document_check_prompt("replica lag", "mysql", "8.0.36", PAGE)
    assert "<stored_records>" in prompt and "Version: 8.0.36" in prompt and "#dbre-oncall" in prompt


def test_unquoted_steps_flags_and_notes_are_dropped():
    made_up = DocumentNote(type="deprecated_command", quote="RESET MASTER", problem="p", severity="high", basis="model_knowledge")
    result, _ = run(a_check(flagged=[FlaggedStep(original="SHOW MASTER LOGS", reason="r")], holds=["invented step", "STOP SLAVE"], notes=[made_up]))
    assert result.flagged_steps == [] and result.steps_that_hold == ["STOP SLAVE"] and result.notes == []
    assert result.verdict == "unknown"   # outdated needs a quoted flagged step or a version note


def test_a_flagged_step_keeps_its_corrected_form_beside_the_original():
    result, _ = run(a_check())
    assert result.verdict == "outdated_for_version" and result.flagged_steps[0].corrected == "SHOW REPLICA STATUS"
    text = compose_document_check("STD-REPL-01", result)
    assert "FLAGGED: SHOW SLAVE STATUS -> on your version: SHOW REPLICA STATUS" in text and "not edited" in text


def test_applies_to_rules_the_version_out_in_code_without_an_llm_call():
    page = {**PAGE, "metadata": {**PAGE["metadata"], "engines": ["mysql"], "applies_to": {"max": "5.7"}}}
    result, llm = run(a_check("valid", []), page=page)
    assert result.verdict == "outdated_for_version" and result.notes[0].type == "version_mismatch" and llm.calls == []
    result, llm = run(a_check("valid", []), version=None, page=page)   # no version: unknown to the hook, so the LLM decides
    assert result.verdict == "valid" and len(llm.calls) == 1


def test_status_and_age_notes_come_from_code_and_age_never_changes_the_verdict():
    old = {**PAGE, "metadata": {**PAGE["metadata"], "last_updated": "2023-01-01"}}
    notes = code_notes(old, 730, TODAY)
    assert [(n.type, n.severity) for n in notes] == [("stale_page", "low")]
    deprecated = {**PAGE, "metadata": {**PAGE["metadata"], "status": "Deprecated"}}
    assert code_notes(deprecated, 730, TODAY)[0].severity == "high" and code_notes(PAGE, 730, TODAY) == []
    result, _ = run(a_check("valid", []), page=old)
    assert result.verdict == "valid" and [n.type for n in result.notes] == ["stale_page"]
    llm_stale = DocumentNote(type="stale_page", quote="STOP SLAVE", problem="old", severity="medium", basis="model_knowledge")
    result, _ = run(a_check("valid", [], notes=[llm_stale]), page=old)
    assert [(n.type, n.severity) for n in result.notes] == [("stale_page", "low")]   # one stale_page note, the code's


def _graph(monkeypatch, llm, overrides=()):
    ticket = {"id": "DBRE-9", "title": "DBRE-9", "category": "", "content": "x", "score": 1.0, "metadata": {"jira_ref": "DBRE-9"}}
    hits = {"tickets": [ticket], "documents": [PAGE]}
    monkeypatch.setattr(rag, "query_candidates", lambda symptom, table_name, **kwargs: [PAGE] if table_name.endswith("documents") else [ticket])
    monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(agent, "check_relevance", lambda *a, **k: to_relevance_check(True, tickets=["DBRE-9"], documents=["STD-REPL-01"]))
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [])
    monkeypatch.setattr(agent, "call_llm", llm)
    cfg = load_config(environ={}, overrides=["checks.ask_version=false", "checks.ticket_check=false", *overrides])
    return cfg, build_incident_graph(cfg, checkpointer=MemorySaver())


def test_the_graph_appends_the_document_check_below_section_1(monkeypatch):
    cfg, graph = _graph(monkeypatch, fake_llm(a_check()))
    state = run_incident("MySQL 8.0.36 replica lag keeps growing", cfg, graph=graph)
    assert state["document_check"].verdict == "outdated_for_version" and state["document_check_id"] == "STD-REPL-01"
    assert "Document check for STD-REPL-01: outdated for version" in state["references"]


def test_a_failing_or_disabled_check_leaves_section_1_as_it_was(monkeypatch):
    def failing(prompt=None, **kwargs):
        if kwargs.get("response_schema") is DocumentCheck:
            raise RuntimeError("provider down")
        return "guidance"
    cfg, graph = _graph(monkeypatch, failing)
    state = run_incident("MySQL 8.0.36 replica lag keeps growing", cfg, graph=graph)
    assert "document_check" not in state and "Document check" not in state["references"] and "STD-REPL-01" in state["references"]
    llm = fake_llm(a_check())
    cfg, graph = _graph(monkeypatch, llm, ["checks.document_check=false"])
    run_incident("MySQL 8.0.36 replica lag keeps growing", cfg, graph=graph)
    assert [c for c in llm.calls if c.get("response_schema") is DocumentCheck] == []
