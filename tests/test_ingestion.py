"""run_ingestion with a fake connector and the storage calls faked: skipping unchanged documents, metadata keys."""
from contextlib import contextmanager
from datetime import datetime

import ingestion
from config import load_config
from sources.base import SourceDocument, Tenant

CFG = load_config()
STORE = CFG.store
TENANT = Tenant("acme", "x.atlassian.net")


def make_doc(source: str, native_id: str, title: str, body: str = "Check the queue.") -> SourceDocument:
    content_type = "jira_issue" if source == "jira" else "confluence_page"
    return SourceDocument.build("acme", source, native_id, content_type=content_type, category="x", title=title,
                                body_text=body, url=f"https://x.example/{native_id}", updated_at=datetime(2026, 12, 1),
                                metadata={"status": "Done"})


class FakeConnector:
    scope = "DBRE"

    def __init__(self, docs, source="jira"):
        self.docs, self.source, self.calls = docs, source, []

    def seed_full(self, tenant):
        self.calls.append("full")
        return self.docs

    def sync_incremental(self, tenant, since, overlap_minutes=15):
        self.calls.append(("incremental", since, overlap_minutes))
        return self.docs

    def list_ids(self, tenant):
        self.calls.append("list_ids")
        return {doc.doc_id.rsplit(":", 1)[1] for doc in self.docs}


def fake_storage(monkeypatch, known, cursor=None):
    stored, sources = [], []
    saved = {"cursor": cursor, "writes": [], "stored": set(), "deleted": [], "marked": [], "lock": True, "lock_keys": []}

    @contextmanager
    def fake_lock(key, db_target=None):
        saved["lock_keys"].append(key)
        yield saved["lock"]
    monkeypatch.setattr(ingestion, "sync_lock", fake_lock)
    monkeypatch.setattr(ingestion, "source_doc_ids", lambda *a, **k: set(saved["stored"]))
    monkeypatch.setattr(ingestion, "delete_document", lambda doc_id, *a, **k: saved["deleted"].append(doc_id))
    monkeypatch.setattr(ingestion, "mark_sources", lambda table, ids, lifecycle, tenant_id, **k: saved["marked"].append((sorted(ids), lifecycle)))
    monkeypatch.setattr(ingestion, "create_sync_state_table", lambda *a, **k: None)
    monkeypatch.setattr(ingestion, "read_cursor", lambda *a, **k: saved["cursor"])
    monkeypatch.setattr(ingestion, "write_cursor", lambda table, tenant, source, scope, value, **k: saved["writes"].append(value))
    monkeypatch.setattr(ingestion, "_saved", saved, raising=False)
    monkeypatch.setattr(ingestion, "create_ingestion_tables", lambda *a, **k: None)
    monkeypatch.setattr(ingestion, "create_sources_table", lambda *a, **k: None)
    monkeypatch.setattr(ingestion, "stored_hashes", lambda *a, **k: known)
    monkeypatch.setattr(ingestion, "store_document", lambda doc, chunked, *a, **k: stored.append(doc) or len(chunked.chunks))
    monkeypatch.setattr(ingestion, "store_source_rows", lambda rows, *a, **k: sources.extend(rows))
    return stored, sources


def test_unchanged_documents_are_skipped(monkeypatch):
    docs = [make_doc("jira", "DBRE-1", "DBRE-1: a"), make_doc("jira", "DBRE-2", "DBRE-2: b")]
    stored, sources = fake_storage(monkeypatch, {docs[0].doc_id: docs[0].content_hash})
    report = ingestion.run_ingestion(FakeConnector(docs), TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert (report.fetched, report.excluded, report.ingested, report.skipped, report.chunks) == (2, 0, 1, 1, 1)
    assert [d.doc_id for d in stored] == [docs[1].doc_id] and [r["doc_id"] for r in sources] == [docs[1].doc_id]


def test_jira_metadata_has_the_keys_the_gate_reads():
    meta = ingestion.store_metadata(make_doc("jira", "DBRE-104", "DBRE-104: Lock wait"))
    assert meta["jira_ref"] == "DBRE-104" and meta["jira_url"] == "https://x.example/DBRE-104"
    assert meta["last_updated"] == "2026-12-01" and meta["status"] == "Done"


def test_confluence_standard_id_comes_from_the_title_or_falls_back_to_the_page_id():
    assert ingestion.store_metadata(make_doc("confluence", "1", "STD-PERF-02: Tuning"))["standard_id"] == "STD-PERF-02"
    assert ingestion.store_metadata(make_doc("confluence", "2", "RB-MYSQL-01 History list"))["standard_id"] == "RB-MYSQL-01"
    meta = ingestion.store_metadata(make_doc("confluence", "3", "Template - Meeting notes"))
    assert meta["standard_id"] == "3" and meta["confluence_url"] == "https://x.example/3"


def test_templates_and_listed_titles_are_not_ingested(monkeypatch):
    docs = [make_doc("confluence", "1", "STD-PERF-02: Tuning"), make_doc("confluence", "2", "Template - Meeting notes"),
            make_doc("confluence", "3", "DBRE"), make_doc("jira", "DBRE-1", "DBRE-1: Set up Atlassian site for incident agent"),
            make_doc("jira", "DBRE-4", "DBRE-4: Aurora MySQL slowdown")]
    stored, sources = fake_storage(monkeypatch, {})
    report = ingestion.run_ingestion(FakeConnector(docs), TENANT, STORE, STORE.documents_table, CFG.ingestion)
    assert (report.fetched, report.excluded, report.ingested) == (5, 3, 2)
    assert [d.title for d in stored] == ["STD-PERF-02: Tuning", "DBRE-4: Aurora MySQL slowdown"]


def test_engine_comes_from_the_engine_label_so_the_engine_filter_can_read_it():
    from vectordb_rag_troubleshooting import detect_ticket_engines
    doc = make_doc("jira", "DBRE-27", "DBRE-27: Lock wait")
    doc.metadata = {"labels": ["aurora-mysql", "engine-aurora-mysql-8-0", "seed-DBRE-104"]}
    assert ingestion.store_metadata(doc)["engine"] == "aurora mysql 8 0"
    assert detect_ticket_engines(ingestion.store_metadata(doc)["engine"]) == {"mysql"}
    doc.metadata = {"labels": ["engine-aurora-postgresql-mysql"]}
    assert detect_ticket_engines(ingestion.store_metadata(doc)["engine"]) == {"postgres", "mysql"}
    doc.metadata = {"labels": ["engine-multi-engine"]}
    assert detect_ticket_engines(ingestion.store_metadata(doc)["engine"]) == set()   # no family: kept for any query
    doc.metadata = {"labels": ["purge-lag"]}
    assert "engine" not in ingestion.store_metadata(doc)


def page(title, labels=()):
    doc = make_doc("confluence", "9", title)
    doc.category, doc.metadata = "supporting", {"labels": list(labels)}
    return doc


def test_a_label_set_by_a_person_wins_over_rules_and_the_llm():
    doc = page("STD-PERF-02: Tuning", labels=["how_to"])
    doc.category = "how_to"
    assert ingestion.categorize(doc, CFG.ingestion, classify=lambda d: "supporting") == "how_to"


def test_title_prefix_rules_categorize_unlabelled_pages():
    assert ingestion.categorize(page("STD-PERF-02: Tuning"), CFG.ingestion, classify=lambda d: "x") == "standard"
    assert ingestion.categorize(page("RB-MYSQL-01 History list"), CFG.ingestion, classify=lambda d: "x") == "how_to"


def test_the_llm_decides_when_there_is_no_label_and_no_rule_and_it_can_be_switched_off():
    doc = page("Failover checklist")
    assert ingestion.categorize(doc, CFG.ingestion, classify=lambda d: "how_to") == "how_to"
    off = CFG.ingestion.model_copy(update={"category_llm": False})
    assert ingestion.categorize(doc, off, classify=lambda d: "how_to") == "supporting"


def test_tickets_keep_their_issue_type():
    ticket = make_doc("jira", "DBRE-1", "DBRE-1: x")
    assert ingestion.categorize(ticket, CFG.ingestion, classify=lambda d: "standard") == "x"


def test_the_first_run_is_full_and_saves_the_newest_updated_time_as_the_cursor(monkeypatch):
    docs = [make_doc("jira", "DBRE-1", "DBRE-1: a"), make_doc("jira", "DBRE-2", "DBRE-2: b")]
    docs[1].updated_at = datetime(2026, 12, 5, 8, 30)
    fake_storage(monkeypatch, {})
    conn = FakeConnector(docs)
    report = ingestion.run_ingestion(conn, TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert conn.calls == ["full", "list_ids"] and report.mode == "full" and report.cursor == "2026-12-05T08:30:00"
    assert ingestion._saved["writes"] == ["2026-12-05T08:30:00"]


def test_a_saved_cursor_makes_the_next_run_incremental_with_the_overlap(monkeypatch):
    docs = [make_doc("jira", "DBRE-1", "DBRE-1: a")]   # updated 2026-12-01, before the cursor: it re-appeared because of the overlap
    fake_storage(monkeypatch, {docs[0].doc_id: docs[0].content_hash}, cursor="2026-12-02T00:00:00")
    conn = FakeConnector(docs)
    report = ingestion.run_ingestion(conn, TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert conn.calls == [("incremental", "2026-12-02T00:00:00", CFG.ingestion.sync_overlap_minutes)]
    assert report.mode == "incremental" and report.skipped == 1 and report.cursor == "2026-12-02T00:00:00"
    assert ingestion._saved["writes"] == []   # the cursor never moves back


def test_full_forces_a_full_load_even_with_a_cursor(monkeypatch):
    fake_storage(monkeypatch, {}, cursor="2026-12-02T00:00:00")
    conn = FakeConnector([make_doc("jira", "DBRE-1", "DBRE-1: a")])
    report = ingestion.run_ingestion(conn, TENANT, STORE, STORE.tickets_table, CFG.ingestion, full=True)
    assert conn.calls == ["full", "list_ids"] and report.mode == "full"


def test_the_cursor_does_not_move_when_storing_fails_halfway(monkeypatch):
    import pytest
    docs = [make_doc("jira", "DBRE-1", "DBRE-1: a"), make_doc("jira", "DBRE-2", "DBRE-2: b")]
    fake_storage(monkeypatch, {})
    calls = []

    def flaky(doc, chunked, *a, **k):
        calls.append(doc.doc_id)
        if len(calls) == 2:
            raise RuntimeError("database went away")
        return len(chunked.chunks)
    monkeypatch.setattr(ingestion, "store_document", flaky)
    with pytest.raises(RuntimeError):
        ingestion.run_ingestion(FakeConnector(docs), TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert ingestion._saved["writes"] == []   # the next run repeats the work and loses none


def test_a_record_with_the_obsolete_label_is_stored_as_obsolete(monkeypatch):
    doc = make_doc("jira", "DBRE-1", "DBRE-1: a")
    doc.metadata = {**doc.metadata, "labels": ["kb-obsolete"]}
    stored, sources = fake_storage(monkeypatch, {})
    report = ingestion.run_ingestion(FakeConnector([doc]), TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert report.obsolete == 1 and stored[0].lifecycle == "obsolete" and sources[0]["lifecycle"] == "obsolete"
    plain = make_doc("jira", "DBRE-2", "DBRE-2: b")
    stored, _ = fake_storage(monkeypatch, {})
    ingestion.run_ingestion(FakeConnector([plain]), TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert stored[0].lifecycle == "active"


def test_a_full_load_removes_records_that_are_gone_from_the_source_and_keeps_a_tombstone(monkeypatch):
    docs = [make_doc("jira", f"DBRE-{n}", f"DBRE-{n}: x") for n in range(1, 5)]
    fake_storage(monkeypatch, {})
    ingestion._saved["stored"] = {d.doc_id for d in docs} | {"acme:jira:DBRE-9"}   # DBRE-9 was deleted in Jira
    report = ingestion.run_ingestion(FakeConnector(docs), TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert report.deleted == 1 and ingestion._saved["deleted"] == ["acme:jira:DBRE-9"]
    assert ingestion._saved["marked"] == [(["acme:jira:DBRE-9"], "deleted")]


def test_an_incremental_run_checks_deletes_only_when_asked(monkeypatch):
    docs = [make_doc("jira", "DBRE-1", "DBRE-1: x")]
    fake_storage(monkeypatch, {docs[0].doc_id: docs[0].content_hash}, cursor="2026-12-02T00:00:00")
    ingestion._saved["stored"] = {docs[0].doc_id, "acme:jira:DBRE-9"}
    conn = FakeConnector(docs)
    ingestion.run_ingestion(conn, TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert "list_ids" not in conn.calls and ingestion._saved["deleted"] == []
    report = ingestion.run_ingestion(conn, TENANT, STORE, STORE.tickets_table, CFG.ingestion, reconcile=True)
    assert "list_ids" in conn.calls and report.deleted == 1


def test_the_delete_check_stops_instead_of_removing_most_of_the_store(monkeypatch):
    import pytest
    docs = [make_doc("jira", "DBRE-1", "DBRE-1: x")]
    fake_storage(monkeypatch, {})
    ingestion._saved["stored"] = {docs[0].doc_id} | {f"acme:jira:DBRE-{n}" for n in range(10, 19)}   # 9 of 10 would go
    with pytest.raises(RuntimeError, match="Delete check stopped"):
        ingestion.run_ingestion(FakeConnector(docs), TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert ingestion._saved["deleted"] == []
    ingestion._saved["stored"] = {"acme:jira:DBRE-5"}   # the source listed nothing at all
    with pytest.raises(RuntimeError, match="Delete check stopped"):
        ingestion.run_ingestion(FakeConnector([]), TENANT, STORE, STORE.tickets_table, CFG.ingestion)


def test_a_second_run_while_the_first_holds_the_lock_does_nothing(monkeypatch):
    stored, _ = fake_storage(monkeypatch, {})
    ingestion._saved["lock"] = False
    conn = FakeConnector([make_doc("jira", "DBRE-1", "DBRE-1: a")])
    report = ingestion.run_ingestion(conn, TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    assert report.mode == "locked" and report.ingested == 0 and conn.calls == [] and stored == []
    assert ingestion._saved["writes"] == [] and ingestion._saved["lock_keys"] == ["sync:acme:jira:DBRE"]


def test_the_lock_is_per_tenant_source_and_project(monkeypatch):
    fake_storage(monkeypatch, {})
    ingestion.run_ingestion(FakeConnector([]), TENANT, STORE, STORE.tickets_table, CFG.ingestion)
    conn = FakeConnector([], source="confluence")
    ingestion.run_ingestion(conn, Tenant("globex", "y"), STORE, STORE.documents_table, CFG.ingestion)
    assert ingestion._saved["lock_keys"] == ["sync:acme:jira:DBRE", "sync:globex:confluence:DBRE"]
