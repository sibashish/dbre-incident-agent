"""Ingest one source (Jira or Confluence) into kb_tickets or kb_documents: connector, chunks, embeddings, store."""
import argparse

from dotenv import dotenv_values

from config import load_config, resolve_control_target
from ingestion import run_ingestion
from secret_resolver import env_secret
from helper.ingestion_store import reset_cursors, reset_source
from sources.base import Tenant
from sources.confluence import ConfluenceConnector
from sources.jira import JiraConnector
from tools.atlassian import guard
from vectordb_rag_troubleshooting import to_pg_table_name, verify_target_available


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", choices=["jira", "confluence"], required=True)
    parser.add_argument("--project", default="DBRE", help="Jira project key or Confluence space key")
    parser.add_argument("--tenant", default="acme")
    parser.add_argument("--db-target", choices=["docker", "aurora"], help="default: store.target in config/default.yaml")
    parser.add_argument("--full", action="store_true", help="load everything again instead of only what changed since the saved cursor")
    parser.add_argument("--reconcile", action="store_true", help="also remove records that no longer exist at the source (always done on a full load; run it nightly)")
    parser.add_argument("--reset", action="store_true", help="drop the target table and this source's kb_sources rows first (v1 seed rows included)")
    args = parser.parse_args()
    guard(args.project)

    cfg = load_config(overrides=[f"store.target={args.db_target}"] if args.db_target else [])
    store = cfg.store
    verify_target_available(store.target)
    env = dotenv_values(".env")
    tenant = Tenant(args.tenant, env["ATLASSIAN_BASE_URL"])
    credentials = (env["ATLASSIAN_BASE_URL"], env["ATLASSIAN_EMAIL"], env_secret("ATLASSIAN_API_TOKEN", env), args.project)
    connector, table = ((JiraConnector, store.tickets_table) if args.source == "jira"
                        else (ConfluenceConnector, store.documents_table))

    if args.reset:
        reset_source(to_pg_table_name(table, store.schema_name), to_pg_table_name(store.sources_table, store.schema_name),
                     args.source, args.tenant, db_target=store.target)
        reset_cursors(to_pg_table_name(cfg.control.sync_state_table, cfg.control.schema_name), args.source, args.tenant,
                      db_target=resolve_control_target(store, cfg.control))
        print(f"Cleared tenant {args.tenant}'s rows of {store.schema_name}.{table} (with parents and sentences) and its {args.source} rows of {store.sources_table}")
    report = run_ingestion(connector(*credentials), tenant, store, table, cfg.ingestion, full=args.full, reconcile=args.reconcile, control=cfg.control)
    if report.mode == "locked":
        print(f"{args.source} -> {table}: another sync of this source is running; nothing done")
        return
    print(f"{args.source} -> {table} ({store.target}, {report.mode} load, cursor {report.cursor}): fetched {report.fetched}, excluded {report.excluded}, ingested {report.ingested}, "
          f"skipped {report.skipped} unchanged, {report.chunks} chunks embedded, "
          f"{report.obsolete} obsolete, {report.deleted} deleted")


if __name__ == "__main__":
    main()
