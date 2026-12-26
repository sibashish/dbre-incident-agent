"""run_ingestion with a fake connector and the storage calls faked: skipping unchanged documents, metadata keys."""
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
    def __init__(self, docs):
        self.docs = docs

    def seed_full(self, tenant):
        return self.docs


def fake_storage(monkeypatch, known):
    stored, sources = [], []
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
