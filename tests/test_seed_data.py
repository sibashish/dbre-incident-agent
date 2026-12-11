"""Checks on seed_data.py that would otherwise only fail halfway through seeding a store."""

import copy
import hashlib
import json

import seed_data
from vectordb_rag_troubleshooting import ENGINE_PATTERNS, detect_ticket_engines


def test_ids_are_unique_and_match_metadata():
    keys = [t["key"] for t in seed_data.TICKETS]
    ids = [p["standard_id"] for p in seed_data.PLAYBOOKS]
    assert len(set(keys)) == len(keys) and len(set(ids)) == len(ids)
    assert [m["jira_ref"] for _, _, _, m in seed_data.RUNBOOK_RECORDS] == keys
    assert [m["standard_id"] for _, _, _, m in seed_data.PLAYBOOK_RECORDS] == ids


def test_content_starts_with_id_and_title():
    for title, content, _, meta in seed_data.RUNBOOK_RECORDS:
        assert content.startswith(f"{meta['jira_ref']}: {title}\n")
    for title, content, _, meta in seed_data.PLAYBOOK_RECORDS:
        assert content.startswith(f"{meta['standard_id']}: {title}\n")


def test_metadata_fits_pinecone():
    # Pinecone metadata values: strings, numbers, booleans or lists of strings
    for _, _, _, meta in seed_data.RUNBOOK_RECORDS + seed_data.PLAYBOOK_RECORDS:
        for value in meta.values():
            assert isinstance(value, (str, int, float, bool)) or (
                isinstance(value, list) and all(isinstance(v, str) for v in value)
            )


def test_playbook_engines_are_known_families():
    for playbook in seed_data.PLAYBOOKS:
        assert set(playbook.get("engines", [])) <= set(ENGINE_PATTERNS)


def test_ticket_engines_parse_to_families():
    assert detect_ticket_engines("RDS MySQL 5.7 to 8.0") == {"mysql"}
    assert detect_ticket_engines("Aurora PostgreSQL 13 to 16") == {"postgres"}
    assert detect_ticket_engines("Aurora PostgreSQL/MySQL") == {"mysql", "postgres"}
    assert detect_ticket_engines("MongoDB 7.0") == {"mongodb"}
    assert detect_ticket_engines("Multi-Engine") == set()


def test_fingerprint_changes_with_the_data():
    records = copy.deepcopy([seed_data.RUNBOOK_RECORDS, seed_data.PLAYBOOK_RECORDS])
    same = hashlib.sha256(json.dumps(records, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    assert same == seed_data.SEED_FINGERPRINT
    records[0][0][3]["status"] = "Open"
    changed = hashlib.sha256(json.dumps(records, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    assert changed != seed_data.SEED_FINGERPRINT


def test_source_rows_cover_every_ticket_and_playbook():
    from seed_data import PLAYBOOKS, TICKETS, to_source_rows

    rows = to_source_rows()
    assert len(rows) == len(TICKETS) + len(PLAYBOOKS)
    assert len({r["doc_id"] for r in rows}) == len(rows)
    assert {r["content_type"] for r in rows} == {"ticket", "document"}
    assert all(r["url"].startswith("https://") and ".example" in r["url"] for r in rows)


def test_postgres_tables_live_in_their_own_schema():
    from config import load_config
    from vectordb_rag_troubleshooting import to_pg_table_name

    store = load_config(environ={}).store
    assert store.schema_name != "public"     # never share tables with v1 (public.dba_*)
    assert to_pg_table_name(store.tickets_table, store.schema_name) == "knowledge.kb_tickets"
