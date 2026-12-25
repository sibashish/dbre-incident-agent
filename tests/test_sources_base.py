"""Source contract: stable IDs, content hash behaviour, and a fake connector satisfying the protocol."""
from datetime import datetime, timezone

from sources.base import LifecycleConfig, SourceConnector, SourceDocument, Tenant, compute_content_hash

WHEN = datetime(2026, 12, 24, tzinfo=timezone.utc)


def make_doc(**changes) -> SourceDocument:
    fields = dict(content_type="jira_issue", category="Bug", title="Lock wait timeout",
                  body_text="ERROR 1205 on orders", url="https://acme-dbre.example/browse/DBRE-104",
                  updated_at=WHEN, metadata={"engine": "mysql", "severity": "high"})
    fields.update(changes)
    return SourceDocument.build("acme", "jira", "DBRE-104", **fields)


def test_doc_id_is_tenant_source_and_native_id():
    assert make_doc().doc_id == "acme:jira:DBRE-104"


def test_same_content_gives_the_same_hash_whatever_the_metadata_key_order():
    a = make_doc(metadata={"engine": "mysql", "severity": "high"})
    b = make_doc(metadata={"severity": "high", "engine": "mysql"})
    assert a.content_hash == b.content_hash


def test_a_change_to_title_body_or_metadata_changes_the_hash():
    base = make_doc().content_hash
    assert make_doc(title="Other").content_hash != base
    assert make_doc(body_text="changed").content_hash != base
    assert make_doc(metadata={"engine": "postgres", "severity": "high"}).content_hash != base


def test_updated_at_alone_does_not_change_the_hash():
    later = datetime(2026, 12, 25, tzinfo=timezone.utc)
    assert make_doc(updated_at=later).content_hash == make_doc().content_hash


def test_title_and_body_are_not_interchangeable_in_the_hash():
    assert compute_content_hash("ab", "c", {}) != compute_content_hash("a", "bc", {})


def test_defaults_are_active_with_empty_metadata():
    doc = SourceDocument.build("acme", "jira", "DBRE-1", content_type="jira_issue", category="Bug", title="t",
                               body_text="b", url="u", updated_at=WHEN)
    assert doc.lifecycle == "active" and doc.metadata == {}


class FakeConnector:
    def __init__(self, docs):
        self.docs = docs

    def fetch(self, tenant, since):
        yield from self.docs

    def seed_full(self, tenant):
        return list(self.fetch(tenant, None))

    def sync_incremental(self, tenant, since):
        return list(self.fetch(tenant, since))

    def retire_obsolete(self, tenant, cfg):
        return [d for d in self.docs if d.lifecycle != "active"]


def test_a_connector_can_be_driven_through_the_contract():
    connector: SourceConnector = FakeConnector([make_doc(), make_doc(lifecycle="obsolete")])
    tenant = Tenant("acme", "acme-dbre.atlassian.net")
    assert len(connector.seed_full(tenant)) == 2
    assert [d.lifecycle for d in connector.retire_obsolete(tenant, LifecycleConfig())] == ["obsolete"]
