"""Live point check (A6b): the current copy when it is newer, the stored copy when the lookup fails, a re-ingest queued."""
from datetime import datetime, timezone

from langgraph.checkpoint.memory import MemorySaver

from helper.run_store import InMemoryRunStore
from incident_runs import queue_reingest
from live_check import LiveCheck, live_line
from sources.base import SourceDocument


def ticket(last_updated="2026-12-01"):
    return {"title": "DBRE-104: Replica lag", "content": "stored body",
            "metadata": {"jira_ref": "DBRE-104", "jira_url": "https://x/browse/DBRE-104", "status": "Resolved", "last_updated": last_updated}}


def page(last_updated="2026-12-01"):
    return {"title": "STD-PERF-02 Slow queries", "content": "stored page",
            "metadata": {"standard_id": "STD-PERF-02", "confluence_url": "https://x/wiki/spaces/DBRE/pages/12345/Slow", "space": "DBRE",
                         "last_updated": last_updated}}


class FakeConnector:
    def __init__(self, source, updated="2026-12-20", fail=None):
        self.source, self.updated, self.fail, self.asked = source, updated, fail, []

    def fetch_one(self, tenant, native_id):
        self.asked.append((tenant.tenant_id, native_id))
        if self.fail:
            raise self.fail
        year, month, day = map(int, self.updated.split("-"))
        return SourceDocument.build(tenant.tenant_id, self.source, native_id, content_type="x", category="Incident", title="STD-PERF-02 Slow queries" if self.source == "confluence" else "DBRE-104: Replica lag",
                                    body_text="live body", url="https://x/live", updated_at=datetime(year, month, day, tzinfo=timezone.utc),
                                    metadata={"status": "Reopened", "labels": []})


def test_a_newer_live_ticket_replaces_the_stored_copy_and_queues_a_reingest():
    queued = []
    jira = FakeConnector("jira")
    refreshed = LiveCheck({"jira": jira}, on_newer=lambda *args: queued.append(args)).refresh(ticket())
    assert jira.asked == [("acme", "DBRE-104")]
    assert refreshed["content"] == "live body" and refreshed["metadata"]["status"] == "Reopened"
    assert refreshed["metadata"]["jira_ref"] == "DBRE-104" and refreshed["metadata"]["last_updated"] == "2026-12-20"
    assert refreshed["metadata"]["live"]["state"] == "newer"
    assert queued == [("jira", "DBRE", "acme:jira:DBRE-104")]
    assert "changed since the stored copy of 2026-12-01" in live_line(refreshed)


def test_an_unchanged_record_keeps_the_stored_copy_and_queues_nothing():
    queued = []
    refreshed = LiveCheck({"jira": FakeConnector("jira", updated="2026-12-01")}, on_newer=lambda *a: queued.append(a)).refresh(ticket())
    assert refreshed["content"] == "stored body" and refreshed["metadata"]["live"]["state"] == "same" and queued == []


def test_a_failed_lookup_falls_back_to_the_stored_copy_and_says_so():
    refreshed = LiveCheck({"jira": FakeConnector("jira", fail=TimeoutError("slow"))}).refresh(ticket())
    assert refreshed["content"] == "stored body" and refreshed["metadata"]["live"] == {"state": "stored", "stored_on": "2026-12-01"}
    assert live_line(refreshed) == "Live lookup failed: the checks read the stored copy (last updated 2026-12-01)."


def test_no_connector_for_the_source_counts_as_a_failed_lookup():
    assert LiveCheck({}).refresh(ticket())["metadata"]["live"]["state"] == "stored"


def test_a_page_is_looked_up_by_the_id_in_its_url_and_its_space_is_the_scope():
    queued = []
    confluence = FakeConnector("confluence")
    refreshed = LiveCheck({"confluence": confluence}, on_newer=lambda *a: queued.append(a)).refresh(page())
    assert confluence.asked == [("acme", "12345")] and queued == [("confluence", "DBRE", "acme:confluence:12345")]
    assert refreshed["metadata"]["standard_id"] == "STD-PERF-02" and refreshed["content"] == "live body"


def test_a_record_with_no_source_keys_is_left_alone():
    record = {"title": "t", "content": "c", "metadata": {"last_updated": "2026-12-01"}}
    assert LiveCheck({"jira": FakeConnector("jira")}).refresh(record) is record and live_line(record) == ""


def test_a_queue_that_is_down_does_not_stop_the_check():
    def broken(*args):
        raise ConnectionError("down")
    assert LiveCheck({"jira": FakeConnector("jira")}, on_newer=broken).refresh(ticket())["content"] == "live body"


def test_the_reingest_is_queued_once_an_hour_for_the_tenant_in_scope():
    store = InMemoryRunStore()
    queue = queue_reingest(lambda: store)
    queue("jira", "DBRE", "acme:jira:DBRE-104")
    queue("jira", "DBRE", "acme:jira:DBRE-104")
    rows = list(store.rows.values())
    assert len(rows) == 1 and rows[0]["kind"] == "reingest" and rows[0]["tenant_id"] == "acme"
    assert rows[0]["payload"] == {"source": "jira", "scope": "DBRE", "doc_id": "acme:jira:DBRE-104"}


def test_no_run_store_means_no_queue_and_no_error():
    queue_reingest(lambda: None)("jira", "DBRE", "acme:jira:DBRE-104")


def _graph(monkeypatch, live, overrides=()):
    import incident_agent_langgraph as agent
    import vectordb_rag_troubleshooting as rag
    from checks import Evidence, TicketCheck
    from config import load_config
    from incident_agent_langgraph import build_incident_graph
    from vectordb_rag_troubleshooting import to_relevance_check
    hit = {"id": "DBRE-104", "title": "DBRE-104: Replica lag", "category": "", "score": 1.0, "content": "stored body", "metadata": ticket()["metadata"]}
    check = TicketCheck(verdict="confirmed_fix", problem="p", resolution="r", notes=[], evidence=[Evidence(date="2026-01-01", quote="live body")])
    seen = []

    def llm(prompt=None, **kwargs):
        seen.append(prompt)
        return check if kwargs.get("response_schema") is TicketCheck else "guidance"
    monkeypatch.setattr(rag, "query_candidates", lambda symptom, table_name, **kwargs: [hit])
    monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(agent, "check_relevance", lambda *a, **k: to_relevance_check(True, tickets=["DBRE-104"]))
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [])
    monkeypatch.setattr(agent, "call_llm", llm)
    cfg = load_config(environ={}, overrides=["checks.ask_version=false", "checks.document_check=false", *overrides])
    return cfg, build_incident_graph(cfg, checkpointer=MemorySaver(), live=live), seen


def test_the_graph_checks_the_live_copy_and_says_so_in_section_1(monkeypatch):
    from incident_agent_langgraph import run_incident
    cfg, graph, seen = _graph(monkeypatch, LiveCheck({"jira": FakeConnector("jira")}), ["checks.live_check=true"])
    refs = run_incident("MySQL 8.0.36 replica lag", cfg, graph=graph)["references"]
    assert "Live copy fetched" in refs and "changed since the stored copy of 2026-12-01" in refs
    assert "live body" in seen[0] and "stored body" not in seen[0]       # the LLM read the live copy


def test_with_live_check_off_the_stored_copy_is_checked_and_nothing_is_fetched(monkeypatch):
    from incident_agent_langgraph import run_incident
    jira = FakeConnector("jira")
    cfg, graph, seen = _graph(monkeypatch, LiveCheck({"jira": jira}))
    refs = run_incident("MySQL 8.0.36 replica lag", cfg, graph=graph)["references"]
    assert jira.asked == [] and "Live" not in refs and "stored body" in seen[0]
