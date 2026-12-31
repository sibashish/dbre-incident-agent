"""Live point check (design 8a, build tracker A6b): before the ticket and document checks, ask Jira or Confluence for the
current state of the 1 to 3 approved records, so a check never judges a copy that was edited since the last sync.

`LiveCheck.refresh(record)` returns the record to check: the live copy when it is newer than the stored one, else the stored
copy. A failed lookup (network, permissions, deleted record) keeps the stored copy and says so. Either way the record's
`metadata["live"]` says which one it is, and Section 1 shows that line. A newer live copy also asks for a re-ingest, so the
index catches up; the check does not wait for it.
"""
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from dotenv import dotenv_values

from secret_resolver import env_secret
from sources.base import Tenant
from tenancy import current_tenant

CONFLUENCE_PAGE_ID = re.compile(r"/pages/(\d+)")


@dataclass
class LiveCheck:
    connectors: dict[str, object]                                    # source -> connector with fetch_one()
    on_newer: Callable[[str, str, str], None] | None = None          # (source, project or space, doc_id): queue a re-ingest

    def refresh(self, record: dict) -> dict:
        target = self.locate(record)
        if target is None:
            return record
        source, native_id, scope = target
        meta = record["metadata"]
        stored_on = meta.get("last_updated", "unknown")
        connector = self.connectors.get(source)
        try:
            if connector is None:
                raise LookupError(f"no {source} credentials")
            live = connector.fetch_one(Tenant(current_tenant(), ""), native_id)
        except Exception as error:   # noqa: BLE001 (any failure falls back to the stored copy, the incident goes on)
            logging.warning("live lookup of %s %s failed: %s", source, native_id, error)
            return {**record, "metadata": {**meta, "live": {"state": "stored", "stored_on": stored_on}}}
        fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if live.updated_at.date().isoformat() <= stored_on:
            return {**record, "metadata": {**meta, "live": {"state": "same", "fetched_at": fetched_at}}}
        from ingestion import store_metadata   # imported here: ingestion pulls in the embedding and chunking code
        if self.on_newer:
            try:
                self.on_newer(source, scope, live.doc_id)
            except Exception:   # noqa: BLE001 (a queue that is down must not stop the check)
                logging.exception("could not queue a re-ingest of %s", live.doc_id)
        metadata = {**meta, **store_metadata(live), "live": {"state": "newer", "fetched_at": fetched_at, "stored_on": stored_on}}
        return {**record, "title": live.title, "content": live.body_text, "metadata": metadata}

    @staticmethod
    def locate(record: dict) -> tuple[str, str, str] | None:
        """(source, id at the source, project or space) of a stored record, or None when its keys are not there."""
        meta = record["metadata"]
        if meta.get("jira_ref"):
            return "jira", meta["jira_ref"], meta["jira_ref"].rsplit("-", 1)[0]
        page = CONFLUENCE_PAGE_ID.search(meta.get("confluence_url") or "")
        if page:
            return "confluence", page.group(1), meta.get("space", "")
        return None


def live_line(record: dict) -> str:
    """One line for Section 1 saying which copy the checks read; empty when no live lookup was made."""
    live = record["metadata"].get("live")
    if not live:
        return ""
    if live["state"] == "stored":
        return f"Live lookup failed: the checks read the stored copy (last updated {live['stored_on']})."
    if live["state"] == "newer":
        return (f"Live copy fetched {live['fetched_at']}: changed since the stored copy of {live['stored_on']}; "
                "the checks read the live copy and the index will catch up.")
    return f"Live copy fetched {live['fetched_at']}: no change since the stored copy."


def atlassian_credentials(scope: str = "", environ=None) -> tuple | None:
    """(base url, email, token, project or space) from ATLASSIAN_* like tools.ingest reads them; None when not all are set."""
    env = {**dotenv_values(".env"), **(os.environ if environ is None else environ)}
    if not (env.get("ATLASSIAN_BASE_URL") and env.get("ATLASSIAN_EMAIL") and env.get("ATLASSIAN_API_TOKEN")):
        return None
    return env["ATLASSIAN_BASE_URL"], env["ATLASSIAN_EMAIL"], env_secret("ATLASSIAN_API_TOKEN", env), scope


def build_connector(source: str, scope: str, environ=None):
    from sources.confluence import ConfluenceConnector
    from sources.jira import JiraConnector
    credentials = atlassian_credentials(scope, environ)
    if credentials is None:
        raise RuntimeError("ATLASSIAN_BASE_URL, ATLASSIAN_EMAIL and ATLASSIAN_API_TOKEN are not set.")
    return (JiraConnector if source == "jira" else ConfluenceConnector)(*credentials)


def build_live_check(on_newer=None, environ=None) -> LiveCheck | None:
    """Jira and Confluence connectors from the same ATLASSIAN_* credentials as ingestion; None when they are not set."""
    if atlassian_credentials(environ=environ) is None:
        return None
    return LiveCheck({source: build_connector(source, "", environ) for source in ("jira", "confluence")}, on_newer)
