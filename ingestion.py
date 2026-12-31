"""run_ingestion(): connector -> chunk -> embed -> store, one visible step after another.

Postgres targets only (docker, aurora); Pinecone ingestion is not built yet.
"""
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Literal

from pydantic import BaseModel

from chunking.strategies import ChunkConfig, chunk_document
from config import ControlConfig, IngestionConfig, StoreConfig, resolve_control_target
from helper.ingestion_store import (create_ingestion_tables, create_sync_state_table, read_cursor, stored_hashes,
                                    store_document, sync_lock, write_cursor, source_doc_ids, mark_sources, delete_document)
from helper.vector_database_helper_gemini import create_sources_table, store_source_rows
from helper.llm import call_llm
from sources.base import SourceConnector, SourceDocument, Tenant
from sources.confluence import KINDS
from vectordb_rag_troubleshooting import to_pg_table_name

STANDARD_ID = re.compile(r"^([A-Z]+(?:-[A-Z0-9]+)+)\b")  # "STD-PERF-02: ..." and "RB-MYSQL-01 ..."


@dataclass
class IngestionReport:
    fetched: int
    excluded: int
    ingested: int
    skipped: int
    chunks: int
    obsolete: int = 0           # records stored this run with the obsolete label
    deleted: int = 0            # records removed because they no longer exist at the source
    mode: str = "full"          # "full" (no cursor yet, or forced), "incremental", or "locked" (another run held the lock, nothing done)
    cursor: str | None = None   # the saved cursor after this run


def store_metadata(doc: SourceDocument) -> dict:
    """Search-hit metadata: what the source gave, plus the keys the gate and Section 1 read (jira_ref, standard_id)."""
    metadata = {**doc.metadata, "last_updated": doc.updated_at.date().isoformat()}
    if doc.source == "jira":
        metadata |= {"jira_ref": doc.doc_id.rsplit(":", 1)[1], "jira_url": doc.url}
        engine = " ".join(label.removeprefix("engine-").replace("-", " ") for label in doc.metadata.get("labels", [])
                          if label.startswith("engine-"))
        if engine:  # "engine-aurora-mysql-8-0" -> "aurora mysql 8 0", which the engine filter's patterns read
            metadata["engine"] = engine
    else:
        match = STANDARD_ID.match(doc.title)
        metadata |= {"standard_id": match.group(1) if match else doc.doc_id.rsplit(":", 1)[1],
                     "confluence_url": doc.url}
    return metadata


def source_row(doc: SourceDocument) -> dict:
    return {"doc_id": doc.doc_id, "source_system": doc.source, "content_type": doc.content_type, "title": doc.title,
            "url": doc.url, "category": doc.category, "lifecycle": doc.lifecycle, "owner": doc.metadata.get("owner"),
            "updated_at": doc.updated_at.date(), "content_hash": doc.content_hash, "seed_fingerprint": None}


class DocumentKind(BaseModel):
    kind: Literal["how_to", "standard", "supporting"]


def classify_with_llm(doc: SourceDocument) -> str:
    prompt = (
        "Classify this wiki page for a database operations knowledge base.\n"
        "standard: a rule or policy that applies broadly (what must be true, who approves, limits and checks).\n"
        "how_to: step-by-step instructions for one task or incident (diagnose, fix, verify).\n"
        "supporting: anything else (plans, meeting notes, background, decisions).\n\n"
        f"Title: {doc.title}\n\n{doc.body_text[:1500]}"
    )
    return call_llm(prompt, temperature=0.0, response_schema=DocumentKind).kind


def categorize(doc: SourceDocument, cfg: IngestionConfig, classify: Callable[[SourceDocument], str] = classify_with_llm) -> str:
    """Pages: the Confluence label if a person set one, else the title-prefix rules, else the LLM, else the connector's
    default. Tickets keep their issue type."""
    if doc.source == "jira" or any(label in KINDS for label in doc.metadata.get("labels", [])):
        return doc.category
    for prefix, kind in cfg.category_rules.items():
        if doc.title.startswith(prefix):
            return kind
    return classify(doc) if cfg.category_llm else doc.category


def is_excluded(doc: SourceDocument, cfg: IngestionConfig) -> bool:
    return doc.title in cfg.exclude_titles or doc.title.startswith(tuple(cfg.exclude_title_prefixes))


def reconcile_deleted(connector: SourceConnector, tenant: Tenant, store: StoreConfig, table: str, cfg: IngestionConfig) -> int:
    """Records that are stored but no longer at the source are tombstoned: chunks removed at once, the kb_sources row kept
    with lifecycle "deleted". Stops (raises) instead of deleting when the source listed nothing, or when the delete would
    remove more than `max_delete_fraction` of what is stored: a lost permission or an API error looks like a mass delete."""
    pg_table = to_pg_table_name(table, store.schema_name)
    sources_table = to_pg_table_name(store.sources_table, store.schema_name)
    at_source = {f"{tenant.tenant_id}:{connector.source}:{native_id}" for native_id in connector.list_ids(tenant)}
    stored = source_doc_ids(sources_table, tenant.tenant_id, connector.source, db_target=store.target)
    gone = sorted(stored - at_source)
    if not gone:
        return 0
    if not at_source or len(gone) / len(stored) > cfg.max_delete_fraction:
        raise RuntimeError(f"Delete check stopped: {len(gone)} of {len(stored)} stored {connector.source} records are missing at "
                           f"the source ({len(at_source)} listed). Check the service account's access, then rerun with --full "
                           f"or raise ingestion.max_delete_fraction.")
    for doc_id in gone:
        delete_document(doc_id, pg_table, tenant.tenant_id, db_target=store.target)
    mark_sources(sources_table, gone, "deleted", tenant.tenant_id, db_target=store.target)
    return len(gone)


def run_ingestion(connector: SourceConnector, tenant: Tenant, store: StoreConfig, table: str,
                  cfg: IngestionConfig, dimensions: int = 768, full: bool = False, reconcile: bool = False,
                  control: ControlConfig | None = None) -> IngestionReport:
    """One run per tenant, source and project or space at a time: a second run that starts while the first is still going
    (a scheduler that fires twice, a retry, a person) does nothing and reports mode "locked". The lock and the cursor live in
    the control database (`control`, default: the store's own), so a Pinecone store works once control.target names Postgres."""
    control = control or ControlConfig()
    control_target = resolve_control_target(store, control)
    with sync_lock(f"sync:{tenant.tenant_id}:{connector.source}:{connector.scope}", db_target=control_target) as acquired:
        if not acquired:
            return IngestionReport(fetched=0, excluded=0, ingested=0, skipped=0, chunks=0, mode="locked")
        return _ingest(connector, tenant, store, table, cfg, dimensions, full, reconcile, control, control_target)


def _ingest(connector: SourceConnector, tenant: Tenant, store: StoreConfig, table: str, cfg: IngestionConfig,
            dimensions: int, full: bool, reconcile: bool, control: ControlConfig, control_target: str) -> IngestionReport:
    """Incremental when a cursor is saved (only what changed since, minus the overlap window), a full load otherwise or
    when `full` is set. The cursor moves only after every changed document is stored, so a crash repeats work and loses none.
    Deletes are found by comparing ids with the source: on a full load and when `reconcile` is set (a nightly job)."""
    pg_table = to_pg_table_name(table, store.schema_name)
    sources_table = to_pg_table_name(store.sources_table, store.schema_name)
    state_table = to_pg_table_name(control.sync_state_table, control.schema_name)

    create_ingestion_tables(pg_table, dimensions=dimensions, db_target=store.target)
    create_sources_table(sources_table, db_target=store.target)
    create_sync_state_table(state_table, db_target=control_target)

    source = connector.source
    cursor = None if full else read_cursor(state_table, tenant.tenant_id, source, connector.scope, db_target=control_target)
    used_cursor = bool(cursor)
    if cursor:
        fetched = connector.sync_incremental(tenant, cursor, cfg.sync_overlap_minutes)
    else:
        fetched = connector.seed_full(tenant)
    docs = [doc for doc in fetched if not is_excluded(doc, cfg)]
    chunk_cfg = ChunkConfig(cfg.chunk_tokens, cfg.parent_tokens, cfg.ticket_tokens)
    known = stored_hashes(pg_table, tenant.tenant_id, db_target=store.target)
    changed = [doc for doc in docs if known.get(doc.doc_id) != doc.content_hash]

    chunk_count = 0
    obsolete = 0
    for doc in changed:
        if cfg.obsolete_label in doc.metadata.get("labels", []):
            doc.lifecycle, obsolete = "obsolete", obsolete + 1   # stored for audit, filtered out of retrieval
        doc.category = categorize(doc, cfg)
        chunked = chunk_document(doc, chunk_cfg)
        doc.metadata = store_metadata(doc)  # after chunking: the hash was computed from the source's own metadata
        chunk_count += store_document(doc, chunked, pg_table, dimensions=dimensions, db_target=store.target)
        store_source_rows([source_row(doc)], sources_table, tenant.tenant_id, db_target=store.target)

    newest = max((doc.updated_at for doc in fetched), default=None)
    if newest is not None:
        newest_iso = newest.isoformat()
        if not cursor or datetime.fromisoformat(newest_iso) > datetime.fromisoformat(cursor):   # the cursor never moves back
            cursor = newest_iso
            write_cursor(state_table, tenant.tenant_id, source, connector.scope, cursor, db_target=control_target)

    deleted = 0
    if reconcile or not used_cursor:
        deleted = reconcile_deleted(connector, tenant, store, table, cfg)

    return IngestionReport(fetched=len(fetched), excluded=len(fetched) - len(docs), ingested=len(changed), skipped=len(docs) - len(changed),
                           chunks=chunk_count, obsolete=obsolete, deleted=deleted, mode="incremental" if used_cursor else "full", cursor=cursor)
