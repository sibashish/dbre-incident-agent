"""The contract every source connector implements, and the normalised record they all produce."""
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterator, Literal, Protocol

Cursor = str  # opaque to the pipeline: an ISO timestamp for Jira and Confluence, a page token for Drive


def with_overlap(since: Cursor, minutes: int) -> Cursor:
    """The cursor moved back by the overlap window, so a change that landed while the last run was fetching is fetched
    again (the content hash skips what has not changed). A cursor without a timezone is read as UTC."""
    moment = datetime.fromisoformat(since)
    moment = moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    return (moment - timedelta(minutes=minutes)).isoformat()


@dataclass(frozen=True)
class Tenant:
    tenant_id: str  # "acme", "globex"
    site: str       # source site or folder this tenant reads, e.g. "acme-dbre.atlassian.net"


def compute_content_hash(title: str, body_text: str, metadata: dict) -> str:
    """sha256 over title, body and metadata; metadata key order does not change the hash."""
    payload = json.dumps([title, body_text, metadata], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class SourceDocument:
    doc_id: str            # stable: "<tenant>:<source>:<native id>", e.g. "acme:jira:DBRE-104"
    tenant_id: str
    source: Literal["jira", "confluence", "gdoc"]
    content_type: str      # "jira_issue", "confluence_page", "gdoc"
    category: str          # tickets: issue type; documents: how_to | standard | supporting
    title: str
    body_text: str         # converted to plain text / markdown
    url: str
    updated_at: datetime
    content_hash: str      # unchanged hash = skip re-embedding
    lifecycle: Literal["active", "obsolete", "deleted"]
    metadata: dict         # engine, severity, status, labels, owner, components, ...

    @classmethod
    def build(cls, tenant_id: str, source: str, native_id: str, *, content_type: str, category: str,
              title: str, body_text: str, url: str, updated_at: datetime,
              lifecycle: str = "active", metadata: dict | None = None) -> "SourceDocument":
        """Fill in doc_id and content_hash so a connector cannot forget or mistype them."""
        metadata = metadata or {}
        return cls(doc_id=f"{tenant_id}:{source}:{native_id}", tenant_id=tenant_id, source=source,
                   content_type=content_type, category=category, title=title, body_text=body_text, url=url,
                   updated_at=updated_at, content_hash=compute_content_hash(title, body_text, metadata),
                   lifecycle=lifecycle, metadata=metadata)


class SourceConnector(Protocol):
    """Connectors only fetch and classify; chunking, embedding, storing and cursors belong to run_ingestion()."""

    scope: str  # the project or space this connector reads; with tenant and source it keys the cursor in sync_state

    def fetch(self, tenant: Tenant, since: Cursor | None) -> Iterator[SourceDocument]: ...

    def seed_full(self, tenant: Tenant) -> list[SourceDocument]:
        """Initial load: fetch(since=None)."""
        ...

    def sync_incremental(self, tenant: Tenant, since: Cursor, overlap_minutes: int = 15) -> list[SourceDocument]:
        """fetch(since=cursor minus the overlap window)."""
        ...

    def list_ids(self, tenant: Tenant) -> set[str]:
        """The native ids (Jira key, Confluence page id) of every record that exists at the source now, with no bodies.
        The ingestion compares them with what is stored to find deletes. Obsolete records come through fetch(): the
        `kb-obsolete` label is in each record's metadata."""
        ...
