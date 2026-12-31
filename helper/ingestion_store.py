"""Storage for ingested documents (Postgres: docker and aurora).

Each searchable table (kb_tickets, kb_documents) keeps the v1 columns, so the existing search still works, plus
typed columns for tenant, document, chunk, level and lifecycle. What the query-time strategies need sits beside it:
`<table>_parents` (auto-merge) and `<table>_sentences` (sentence window). Only tickets and leaves are embedded.
"""
import hashlib
import logging
from collections import Counter
from contextlib import contextmanager
from datetime import datetime

from psycopg.types.json import Jsonb

from chunking.strategies import ChunkedDocument
from helper.gemini_helper import embed_text
from helper.vector_database_helper_gemini import DbTarget, build_pg_connection, create_vector_table, ensure_app_role, secure_table
from sources.base import SourceDocument

logger = logging.getLogger("ingestion_store")

CHUNK_COLUMNS = {
    "tenant_id": "TEXT", "doc_id": "TEXT", "chunk_id": "TEXT", "source_system": "TEXT", "content_type": "TEXT",
    "level": "TEXT", "section": "TEXT", "parent_id": "TEXT", "sentence_start": "INT", "sentence_end": "INT",
    "lifecycle": "TEXT NOT NULL DEFAULT 'active'", "updated_at": "TIMESTAMPTZ", "content_hash": "TEXT",
}


def parents_table(table_name: str) -> str:
    return f"{table_name}_parents"


def sentences_table(table_name: str) -> str:
    return f"{table_name}_sentences"


def create_ingestion_tables(table_name: str, dimensions: int = 768, db_target: DbTarget | None = None) -> None:
    """Creates (or upgrades, keeping existing rows) the searchable table and its parents and sentences tables."""
    create_vector_table(table_name=table_name, dimensions=dimensions, db_target=db_target)
    bare_name = table_name.rpartition(".")[2]
    with build_pg_connection(register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            for column, definition in CHUNK_COLUMNS.items():
                cur.execute(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS {column} {definition};")
            cur.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{bare_name}_chunk_id ON {table_name} (chunk_id);")
            cur.execute(f"CREATE INDEX IF NOT EXISTS idx_{bare_name}_doc_id ON {table_name} (doc_id);")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {parents_table(table_name)} (
                    chunk_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    section TEXT,
                    sentence_start INT NOT NULL,
                    sentence_end INT NOT NULL,
                    content TEXT NOT NULL
                );
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {sentences_table(table_name)} (
                    doc_id TEXT NOT NULL,
                    sentence_index INT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    section TEXT,
                    content TEXT NOT NULL,
                    PRIMARY KEY (doc_id, sentence_index)
                );
                """
            )
            ensure_app_role(conn)
            for table in (table_name, parents_table(table_name), sentences_table(table_name)):
                secure_table(conn, table)
        conn.commit()


def store_document(doc: SourceDocument, chunked: ChunkedDocument, table_name: str, dimensions: int = 768,
                   db_target: DbTarget | None = None) -> int:
    """Replaces every stored row of the document with its new chunks; returns how many chunks were embedded."""
    searchable = [chunk for chunk in chunked.chunks if chunk.level != "parent"]
    parents = [chunk for chunk in chunked.chunks if chunk.level == "parent"]
    vectors = [embed_text(chunk.embed_text, dimensions=dimensions) for chunk in searchable]  # before the transaction
    metadata = {**doc.metadata, "doc_id": doc.doc_id, "url": doc.url, "source_system": doc.source, "lifecycle": doc.lifecycle}
    parent_spans = {p.chunk_id: p for p in parents}
    leaf_counts = Counter(chunk.parent_id for chunk in searchable if chunk.parent_id)
    with build_pg_connection(db_target=db_target, tenant_id=doc.tenant_id) as conn:
        with conn.cursor() as cur:
            for table in (table_name, parents_table(table_name), sentences_table(table_name)):
                cur.execute(f"DELETE FROM {table} WHERE doc_id = %s;", (doc.doc_id,))
            for chunk, vector in zip(searchable, vectors):
                parent = parent_spans.get(chunk.parent_id)
                chunk_metadata = {**metadata, "chunk_id": chunk.chunk_id, "level": chunk.level, "section": chunk.section}
                if parent:  # what the query-time strategies need, so a hit alone is enough to widen it
                    chunk_metadata |= {"parent_id": parent.chunk_id, "parent_leaf_count": leaf_counts[parent.chunk_id],
                                       "parent_start": parent.sentence_start, "parent_end": parent.sentence_end,
                                       "sentence_start": chunk.sentence_start, "sentence_end": chunk.sentence_end}
                cur.execute(
                    f"""
                    INSERT INTO {table_name} (title, category, content, metadata, embedding, tenant_id, doc_id,
                        chunk_id, source_system, content_type, level, section, parent_id, sentence_start,
                        sentence_end, lifecycle, updated_at, content_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (doc.title, doc.category, chunk.text, Jsonb(chunk_metadata), vector, doc.tenant_id, doc.doc_id,
                     chunk.chunk_id, doc.source, doc.content_type, chunk.level, chunk.section, chunk.parent_id,
                     chunk.sentence_start, chunk.sentence_end, doc.lifecycle, doc.updated_at, doc.content_hash),
                )
            for parent in parents:
                cur.execute(
                    f"INSERT INTO {parents_table(table_name)} (chunk_id, tenant_id, doc_id, section, sentence_start, "
                    f"sentence_end, content) VALUES (%s, %s, %s, %s, %s, %s, %s);",
                    (parent.chunk_id, doc.tenant_id, doc.doc_id, parent.section, parent.sentence_start,
                     parent.sentence_end, parent.text),
                )
            for sentence in chunked.sentences:
                cur.execute(
                    f"INSERT INTO {sentences_table(table_name)} (doc_id, sentence_index, tenant_id, section, content) "
                    f"VALUES (%s, %s, %s, %s, %s);",
                    (doc.doc_id, sentence.index, doc.tenant_id, sentence.section, sentence.text),
                )
        conn.commit()
    logger.info(f"Stored {doc.doc_id}: {len(searchable)} chunks, {len(parents)} parents, "
                f"{len(chunked.sentences)} sentences in '{table_name}'.")
    return len(searchable)


@contextmanager
def sync_lock(key: str, db_target: DbTarget | None = None):
    """One sync per key at a time. Yields True when this run holds the lock, False when another run does (the caller
    does nothing). A Postgres session advisory lock lives on its own connection for the whole run and is released by the
    database if the process dies, so a crash never leaves a stuck lock. Needs a direct connection, not a transaction-pooling
    proxy (PgBouncer in transaction mode): the pool would hand the lock to another session."""
    with build_pg_connection(register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(hashtext(%s));", (key,))
            acquired = cur.fetchone()[0]
        conn.commit()   # no open transaction while the long run goes on
        try:
            yield acquired
        finally:
            if acquired:
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_unlock(hashtext(%s));", (key,))
                conn.commit()


def create_sync_state_table(table_name: str, db_target: DbTarget | None = None) -> None:
    with build_pg_connection(register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    tenant_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    cursor TEXT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    PRIMARY KEY (tenant_id, source, scope)
                );
                """
            )
        conn.commit()


def read_cursor(table_name: str, tenant_id: str, source: str, scope: str, db_target: DbTarget | None = None) -> str | None:
    """The saved sync cursor of one tenant, source and project or space; None before the first sync."""
    with build_pg_connection(register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT cursor FROM {table_name} WHERE tenant_id = %s AND source = %s AND scope = %s;",
                        (tenant_id, source, scope))
            row = cur.fetchone()
            return row[0] if row else None


def write_cursor(table_name: str, tenant_id: str, source: str, scope: str, cursor: str,
                 db_target: DbTarget | None = None) -> None:
    with build_pg_connection(register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"INSERT INTO {table_name} (tenant_id, source, scope, cursor) VALUES (%s, %s, %s, %s) "
                f"ON CONFLICT (tenant_id, source, scope) DO UPDATE SET cursor = EXCLUDED.cursor, updated_at = now();",
                (tenant_id, source, scope, cursor),
            )
        conn.commit()


def delete_document(doc_id: str, table_name: str, tenant_id: str, db_target: DbTarget | None = None) -> None:
    """Removes every row of one document (tombstone: deleted at the source)."""
    with build_pg_connection(register_vec=False, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            for table in (table_name, parents_table(table_name), sentences_table(table_name)):
                cur.execute(f"DELETE FROM {table} WHERE doc_id = %s;", (doc_id,))
        conn.commit()


def source_doc_ids(sources_table: str, tenant_id: str, source: str, db_target: DbTarget | None = None) -> set[str]:
    """doc_ids of one tenant's source that are in kb_sources and not already tombstoned."""
    with build_pg_connection(register_vec=False, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT doc_id FROM {sources_table} WHERE source_system = %s AND tenant_id = %s AND doc_id LIKE %s "
                        f"AND lifecycle IS DISTINCT FROM 'deleted';", (source, tenant_id, f"{tenant_id}:{source}:%"))
            return {row[0] for row in cur.fetchall()}


def mark_sources(sources_table: str, doc_ids: list[str], lifecycle: str, tenant_id: str, db_target: DbTarget | None = None) -> None:
    """Sets the lifecycle of one tenant's kb_sources rows: a "deleted" row is the tombstone (the record is gone from the store)."""
    with build_pg_connection(register_vec=False, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            cur.execute(f"UPDATE {sources_table} SET lifecycle = %s WHERE doc_id = ANY(%s);", (lifecycle, doc_ids))
        conn.commit()


def reset_source(table_name: str, sources_table: str, source_system: str, tenant_id: str, db_target: DbTarget | None = None) -> None:
    """Clears one tenant's rows in the table, its parents and sentences (v1 seed rows included), and that source's rows of
    the tenant in kb_sources. Other tenants' rows are untouched. An admin connection, so it works whatever the policies say."""
    with build_pg_connection(register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            for table in (table_name, parents_table(table_name), sentences_table(table_name)):
                cur.execute("SELECT to_regclass(%s);", (table,))
                if cur.fetchone()[0] is not None:
                    cur.execute(f"DELETE FROM {table} WHERE tenant_id = %s;", (tenant_id,))
            cur.execute("SELECT to_regclass(%s);", (sources_table,))
            if cur.fetchone()[0] is not None:
                cur.execute(f"DELETE FROM {sources_table} WHERE source_system = %s AND tenant_id = %s;", (source_system, tenant_id))
        conn.commit()


def reset_cursors(sync_state_table: str, source_system: str, tenant_id: str, db_target: DbTarget | None = None) -> None:
    """Removes that tenant's cursors for the source (the control database), so the next sync is a full load."""
    with build_pg_connection(register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass(%s);", (sync_state_table,))
            if cur.fetchone()[0] is not None:
                cur.execute(f"DELETE FROM {sync_state_table} WHERE source = %s AND tenant_id = %s;", (source_system, tenant_id))
        conn.commit()


def ingest_fingerprint(sources_table: str, db_target: DbTarget | None = None) -> tuple[str, int]:
    """(short hash over every ingested document's id and content hash, document count) from kb_sources."""
    with build_pg_connection(register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass(%s);", (sources_table,))
            if cur.fetchone()[0] is None:
                return "", 0
            cur.execute(f"SELECT doc_id, content_hash FROM {sources_table} ORDER BY doc_id;")
            rows = cur.fetchall()
    return hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()[:12], len(rows)


def stored_hashes(table_name: str, tenant_id: str, db_target: DbTarget | None = None) -> dict[str, str]:
    """doc_id -> content_hash of every ingested document of this tenant in the table; v1 seed rows (no doc_id) are left out."""
    with build_pg_connection(register_vec=False, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT DISTINCT doc_id, content_hash FROM {table_name} WHERE doc_id IS NOT NULL AND tenant_id = %s;", (tenant_id,))
            return {doc_id: content_hash for doc_id, content_hash in cur.fetchall()}


def fetch_sentences(doc_id: str, first: int, last: int, table_name: str, tenant_id: str,
                    db_target: DbTarget | None = None) -> list[str]:
    """Sentences first..last (inclusive) of one of the tenant's documents, in order: the sentence window."""
    with build_pg_connection(register_vec=False, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT content FROM {sentences_table(table_name)} "
                f"WHERE doc_id = %s AND tenant_id = %s AND sentence_index BETWEEN %s AND %s ORDER BY sentence_index;",
                (doc_id, tenant_id, first, last),
            )
            return [row[0] for row in cur.fetchall()]


def fetch_parent(parent_id: str, table_name: str, tenant_id: str, db_target: DbTarget | None = None) -> str | None:
    """Text of one parent chunk of this tenant: the auto-merge replacement for its matched leaves."""
    with build_pg_connection(register_vec=False, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT content FROM {parents_table(table_name)} WHERE chunk_id = %s AND tenant_id = %s;", (parent_id, tenant_id))
            row = cur.fetchone()
            return row[0] if row else None
