"""Seeds the ticket and document stores (kb_tickets, kb_documents) and the kb_sources registry of one backend from seed_data.py, without prompting.

Run it before demos and evals. Every record carries the data's fingerprint (seed_data.SEED_FINGERPRINT),
so the assistant and the evals can tell when a store holds older seed data.

    python seed.py --db-target docker             # seed empty stores; report stale ones
    python seed.py --db-target aurora --reset     # drop both stores and seed them again
    python seed.py --db-target pinecone --check   # report only; exit 1 if a store is empty or stale
"""

import argparse
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from helper.pinecone_vectordb_helper import drop_pinecone_namespace  # noqa: E402
from helper.vector_database_helper_gemini import build_pg_connection  # noqa: E402
from seed_data import PLAYBOOK_RECORDS, RUNBOOK_RECORDS, SEED_FINGERPRINT, to_source_rows  # noqa: E402
from vectordb_rag_troubleshooting import (  # noqa: E402
    DOCUMENTS_TABLE,
    SOURCES_TABLE,
    TICKETS_TABLE,
    create_sources_store,
    query_store_count,
    create_store,
    query_vector_db,
    store_record,
    store_sources,
    to_pg_table_name,
    verify_target_available,
)

STORES = {TICKETS_TABLE: RUNBOOK_RECORDS, DOCUMENTS_TABLE: PLAYBOOK_RECORDS}
SOURCE_ROWS = to_source_rows()
# Any text works: the probe only reads the top hit's fingerprint (every record carries the same one)
PROBE_QUERY = "database incident"
PINECONE_WAIT_SECONDS = 60


def store_status(table: str, vectordb_type: str) -> str:
    """'empty', 'stale' (wrong record count or another seed version) or 'current'."""
    create_store(table_name=table, vectordb_type=vectordb_type, dimensions=768)
    count = query_store_count(table, vectordb_type=vectordb_type)
    if count == 0:
        return "empty"
    if count != len(STORES[table]):
        return "stale"
    hits = query_vector_db(PROBE_QUERY, "dense", 1, table_name=table, vectordb_type=vectordb_type)
    if not hits or hits[0]["metadata"].get("seed_fingerprint") != SEED_FINGERPRINT:
        return "stale"
    return "current"


def sources_status(vectordb_type: str) -> str:
    """kb_sources: 'current' when every row is there with this seed's fingerprint."""
    create_sources_store(vectordb_type)
    with build_pg_connection(register_vec=False, db_target=vectordb_type) as conn:
        with conn.cursor() as cur:
            pg_table = to_pg_table_name(SOURCES_TABLE)
            cur.execute(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE seed_fingerprint = %s) FROM {pg_table};", (SEED_FINGERPRINT,))
            total, current = cur.fetchone()
    if total == 0:
        return "empty"
    return "current" if total == current == len(SOURCE_ROWS) else "stale"


def seed_status(vectordb_type: str) -> dict[str, str]:
    status = {table: store_status(table, vectordb_type) for table in STORES}
    if vectordb_type != "pinecone":
        status[SOURCES_TABLE] = sources_status(vectordb_type)
    return status


def delete_store_records(table: str, vectordb_type: str) -> None:
    if vectordb_type == "pinecone":
        drop_pinecone_namespace(table)
        return
    with build_pg_connection(register_vec=False, db_target=vectordb_type) as conn:
        with conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {to_pg_table_name(table)};")
        conn.commit()


def wait_for_pinecone_count(table: str, expected: int) -> None:
    """Pinecone writes are eventually consistent: wait until the namespace reports every record."""
    deadline = time.monotonic() + PINECONE_WAIT_SECONDS
    while query_store_count(table, vectordb_type="pinecone") != expected:
        if time.monotonic() > deadline:
            print(f"  Warning: {table} still doesn't report {expected} records; run --check in a minute.")
            return
        time.sleep(2)


def store_seed_records(table: str, vectordb_type: str) -> None:
    if table == SOURCES_TABLE:
        create_sources_store(vectordb_type)
        store_sources([{**row, "seed_fingerprint": SEED_FINGERPRINT} for row in SOURCE_ROWS], vectordb_type)
        print(f"  Seeded {table} with {len(SOURCE_ROWS)} rows.")
        return
    records = STORES[table]
    create_store(table_name=table, vectordb_type=vectordb_type, dimensions=768)
    for title, content, category, meta in records:
        store_record(
            title,
            content,
            category,
            {**meta, "seed_fingerprint": SEED_FINGERPRINT},
            table_name=table,
            vectordb_type=vectordb_type,
        )
    if vectordb_type == "pinecone":
        wait_for_pinecone_count(table, len(records))
    print(f"  Seeded {table} with {len(records)} records.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed kb_tickets, kb_documents and kb_sources from seed_data.py.")
    parser.add_argument(
        "--db-target",
        choices=["docker", "aurora", "pinecone"],
        default=os.getenv("DB_TARGET", "docker"),
        help="Vector backend to seed (default: $DB_TARGET, else docker).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reset", action="store_true", help="Drop the stores and seed them again.")
    mode.add_argument("--check", action="store_true", help="Only report; exit 1 if a store is empty or stale.")
    args = parser.parse_args()

    verify_target_available(args.db_target)
    print(f"Seed data fingerprint {SEED_FINGERPRINT} | target {args.db_target}")
    needs_reset = False
    for table, state in seed_status(args.db_target).items():
        print(f"  {table}: {state}")
        if args.check:
            needs_reset = needs_reset or state != "current"
        elif args.reset:
            delete_store_records(table, args.db_target)
            store_seed_records(table, args.db_target)
        elif state == "empty":
            store_seed_records(table, args.db_target)
        elif state == "stale":
            needs_reset = True

    if needs_reset:
        print(f"A store is empty or holds other seed data. Run: python seed.py --db-target {args.db_target} --reset")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
