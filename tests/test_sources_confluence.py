"""Confluence connector with a fake HTTP session: storage-to-markdown, paging, labels, comments, the document built."""
from sources.base import Tenant
from sources.confluence import ConfluenceConnector, storage_to_markdown

TENANT = Tenant("acme", "x.atlassian.net")


def test_headings_paragraphs_and_inline_marks():
    storage = "<h2>Overview</h2><p>Use <strong>RDS Proxy</strong> and <code>max_connections</code>.</p>"
    assert storage_to_markdown(storage) == "## Overview\n\nUse **RDS Proxy** and `max_connections`."


def test_lists_links_and_macros():
    storage = ('<ol><li>Check status</li><li>See <a href="https://example.com/x">the doc</a></li></ol>'
               '<ac:structured-macro ac:name="info"><ac:rich-text-body><p>Careful</p></ac:rich-text-body></ac:structured-macro>')
    assert storage_to_markdown(storage) == "1. Check status\n1. See [the doc](https://example.com/x)\n\nCareful"


def test_entities_and_empty_input():
    assert storage_to_markdown("<p>a &amp; b &lt; c</p>") == "a & b < c"
    assert storage_to_markdown("") == ""


def page(page_id, title, created="2026-12-24T10:00:00.000Z", version=1, body="<p>text</p>"):
    return {"id": page_id, "title": title, "status": "current", "version": {"number": version, "createdAt": created},
            "body": {"storage": {"value": body}}, "_links": {"webui": f"/spaces/DBRE/pages/{page_id}"}}


class FakeSession:
    def __init__(self, pages_by_path, labels, comments=None):
        self.pages_by_path, self.labels, self.comments, self.urls = pages_by_path, labels, comments or {}, []

    def get(self, url, auth, params, timeout):
        path = url.split("x.atlassian.net", 1)[1]
        self.urls.append((path, params))
        if path == "/wiki/api/v2/spaces":
            reply = {"results": [{"id": "655364", "key": "DBRE"}]}
        elif path.endswith("/labels"):
            reply = {"results": [{"name": n} for n in self.labels.get(path.split("/")[5], [])]}
        elif path.endswith("/footer-comments"):
            reply = {"results": self.comments.get(path.split("/")[5], [])}
        else:
            reply = self.pages_by_path[path]

        class Response:
            def raise_for_status(self): pass
            def json(self): return reply
        return Response()


PAGES = "/wiki/api/v2/spaces/655364/pages"


def connector(pages_by_path, labels=None, comments=None):
    session = FakeSession(pages_by_path, labels or {}, comments)
    return ConfluenceConnector("https://x.atlassian.net/", "me@example.com", "token", "DBRE", session), session


def test_full_load_follows_the_next_link():
    jira, _ = connector({PAGES: {"results": [page("1", "A")], "_links": {"next": PAGES + "?cursor=c2"}},
                         PAGES + "?cursor=c2": {"results": [page("2", "B")]}})
    assert [d.doc_id for d in jira.seed_full(TENANT)] == ["acme:confluence:1", "acme:confluence:2"]


def test_page_becomes_a_normalised_document_with_labels_and_comments():
    comment = {"body": {"storage": {"value": "<p>Still valid.</p>"}}, "version": {"createdAt": "2026-12-24T12:00:00.000Z"}}
    conn, _ = connector({PAGES: {"results": [page("7", "STD-CONN-01: Connectivity", version=2,
                                                   body="<h2>Overview</h2><p>Timeouts.</p>")]}},
                        labels={"7": ["standard", "seed-std-conn-01"]}, comments={"7": [comment]})
    doc = conn.seed_full(TENANT)[0]
    assert doc.category == "standard" and doc.content_type == "confluence_page" and doc.lifecycle == "active"
    assert doc.body_text == "## Overview\n\nTimeouts.\n\n## Comments\n\n- Still valid. (2026-12-24)"
    assert doc.url == "https://x.atlassian.net/wiki/spaces/DBRE/pages/7"
    assert doc.metadata["labels"] == ["seed-std-conn-01", "standard"] and doc.metadata["version"] == 2


def test_a_page_without_a_kind_label_is_supporting():
    conn, _ = connector({PAGES: {"results": [page("3", "Notes")]}}, labels={"3": ["engine-mysql"]})
    assert conn.seed_full(TENANT)[0].category == "supporting"


def test_since_skips_pages_not_changed_after_the_cursor():
    old, new = page("1", "Old", "2026-12-20T00:00:00.000Z"), page("2", "New", "2026-12-24T10:00:00.000Z")
    conn, _ = connector({PAGES: {"results": [old, new]}})
    assert [d.title for d in conn.fetch(TENANT, "2026-12-23T00:00:00.000Z")] == ["New"]


def test_a_new_version_changes_the_hash():
    first = connector({PAGES: {"results": [page("1", "A", body="<p>one</p>")]}})[0].seed_full(TENANT)[0]
    second = connector({PAGES: {"results": [page("1", "A", body="<p>one two</p>")]}})[0].seed_full(TENANT)[0]
    assert first.content_hash != second.content_hash


def test_incremental_sync_returns_only_pages_changed_after_the_cursor_minus_the_overlap():
    old, near, new = (page("1", "Old", "2026-12-20T00:00:00.000Z"), page("2", "Near", "2026-12-23T23:50:00.000Z"),
                      page("3", "New", "2026-12-24T10:00:00.000Z"))
    conn, _ = connector({PAGES: {"results": [old, near, new]}})
    titles = [d.title for d in conn.sync_incremental(TENANT, "2026-12-24T00:00:00+00:00", overlap_minutes=15)]
    assert titles == ["Near", "New"] and conn.scope == "DBRE"   # "Near" landed 10 minutes before the cursor


def test_list_ids_follows_the_next_link_and_asks_for_no_bodies():
    conn, session = connector({PAGES: {"results": [page("1", "A")], "_links": {"next": PAGES + "?cursor=c2"}},
                               PAGES + "?cursor=c2": {"results": [page("2", "B")]}})
    assert conn.list_ids(TENANT) == {"1", "2"}
    assert all("body-format" not in (params or {}) for path, params in session.urls if path.startswith(PAGES))
