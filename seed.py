"""Seeds the ticket and document stores (kb_tickets, kb_documents) and the kb_sources registry of one backend from seed_data.py, without prompting.

Run it before demos and evals. Every record carries the data's fingerprint (seed_data.SEED_FINGERPRINT),
so the assistant and the evals can tell when a store holds older seed data. Table names, the schema and
the default target come from config/default.yaml (store section).

    python seed.py --db-target docker             # seed empty stores; report stale ones
    python seed.py --db-target aurora --reset     # drop the stores and seed them again
    python seed.py --db-target pinecone --check   # report only; exit 1 if a store is empty or stale
"""

import argparse
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from config import StoreConfig, load_config  # noqa: E402
from helper.pinecone_vectordb_helper import drop_pinecone_namespace  # noqa: E402
from helper.vector_database_helper_gemini import build_pg_connection  # noqa: E402
from tenancy import current_tenant, tenant_namespace, tenant_scope  # noqa: E402
from seed_data import PLAYBOOK_RECORDS, RUNBOOK_RECORDS, SEED_FINGERPRINT, to_source_rows  # noqa: E402
from vectordb_rag_troubleshooting import (  # noqa: E402
    create_sources_store,
    create_store,
    query_store_count,
    query_vector_db,
    store_record,
    store_sources,
    to_pg_table_name,
    verify_target_available,
)

SOURCE_ROWS = to_source_rows()
# Any text works: the probe only reads the top hit's fingerprint (every record carries the same one)
PROBE_QUERY = "database incident"
PINECONE_WAIT_SECONDS = 60


def select_records(store: StoreConfig) -> dict[str, list]:
    """The vector stores and the seed records each one holds."""
    return {store.tickets_table: RUNBOOK_RECORDS, store.documents_table: PLAYBOOK_RECORDS}


def query_table_status(table: str, store: StoreConfig) -> str:
    """'empty', 'stale' (wrong record count or another seed version) or 'current'."""
    create_store(table_name=table, store=store, dimensions=768)
    count = query_store_count(table, store=store)
    if count == 0:
        return "empty"
    if count != len(select_records(store)[table]):
        return "stale"
    hits = query_vector_db(PROBE_QUERY, "dense", 1, table_name=table, store=store)
    if not hits or hits[0]["metadata"].get("seed_fingerprint") != SEED_FINGERPRINT:
        return "stale"
    return "current"


def query_sources_status(store: StoreConfig) -> str:
    """kb_sources: 'current' when every row is there with this seed's fingerprint."""
    create_sources_store(store)
    with build_pg_connection(register_vec=False, db_target=store.target) as conn:
        with conn.cursor() as cur:
            pg_table = to_pg_table_name(store.sources_table, store.schema_name)
            cur.execute(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE seed_fingerprint = %s) FROM {pg_table} WHERE tenant_id = %s;",
                        (SEED_FINGERPRINT, current_tenant()))
            total, current = cur.fetchone()
    if total == 0:
        return "empty"
    return "current" if total == current == len(SOURCE_ROWS) else "stale"


def seed_status(store: StoreConfig) -> dict[str, str]:
    status = {table: query_table_status(table, store) for table in select_records(store)}
    if store.target != "pinecone":
        status[store.sources_table] = query_sources_status(store)
    return status


def delete_store_records(table: str, store: StoreConfig) -> None:
    tenant_id = current_tenant()
    if store.target == "pinecone":
        drop_pinecone_namespace(tenant_namespace(tenant_id, table))
        return
    with build_pg_connection(register_vec=False, db_target=store.target) as conn:     # admin connection: clears one tenant's rows only
        with conn.cursor() as cur:
            pg_table = to_pg_table_name(table, store.schema_name)
            cur.execute("SELECT to_regclass(%s);", (pg_table,))
            if cur.fetchone()[0] is not None:
                cur.execute(f"DELETE FROM {pg_table} WHERE tenant_id = %s;", (tenant_id,))
        conn.commit()


def wait_for_pinecone_count(table: str, expected: int, store: StoreConfig) -> None:
    """Pinecone writes are eventually consistent: wait until the namespace reports every record."""
    deadline = time.monotonic() + PINECONE_WAIT_SECONDS
    while query_store_count(table, store=store) != expected:
        if time.monotonic() > deadline:
            print(f"  Warning: {table} still doesn't report {expected} records; run --check in a minute.")
            return
        time.sleep(2)


def store_seed_records(table: str, store: StoreConfig) -> None:
    if table == store.sources_table:
        create_sources_store(store)
        store_sources([{**row, "seed_fingerprint": SEED_FINGERPRINT} for row in SOURCE_ROWS], store)
        print(f"  Seeded {table} with {len(SOURCE_ROWS)} rows.")
        return
    records = select_records(store)[table]
    create_store(table_name=table, store=store, dimensions=768)
    for title, content, category, meta in records:
        store_record(
            title,
            content,
            category,
            {**meta, "seed_fingerprint": SEED_FINGERPRINT},
            table_name=table,
            store=store,
        )
    if store.target == "pinecone":
        wait_for_pinecone_count(table, len(records), store)
    print(f"  Seeded {table} with {len(records)} records.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed kb_tickets, kb_documents and kb_sources from seed_data.py.")
    parser.add_argument("--tenant", help="The tenant to seed (default: tenancy.default_tenant). Only that tenant's records are checked, cleared and written.")
    parser.add_argument("--db-target", choices=["docker", "aurora", "pinecone"],
                        help="Vector backend to seed (default: store.target in config/default.yaml, or $DB_TARGET).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reset", action="store_true", help="Drop the stores and seed them again.")
    mode.add_argument("--check", action="store_true", help="Only report; exit 1 if a store is empty or stale.")
    args = parser.parse_args()
    cfg = load_config(overrides=[f"store.target={args.db_target}"] if args.db_target else [])
    store = cfg.store
    tenant = args.tenant or cfg.tenancy.default_tenant

    verify_target_available(store.target)
    print(f"Seed data fingerprint {SEED_FINGERPRINT} | target {store.target} | tenant {tenant}")
    with tenant_scope(tenant):
        return seed_tenant(args, store)


def seed_tenant(args, store: StoreConfig) -> int:
    needs_reset = False
    for table, state in seed_status(store).items():
        print(f"  {table}: {state}")
        if args.check:
            needs_reset = needs_reset or state != "current"
        elif args.reset:
            delete_store_records(table, store)
            store_seed_records(table, store)
        elif state == "empty":
            store_seed_records(table, store)
        elif state == "stale":
            needs_reset = True

    if needs_reset:
        print(f"A store is empty or holds other seed data. Run: python seed.py --db-target {store.target} --reset")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
