"""Jira connector with a fake HTTP session: ADF conversion, paging, the JQL used, and the document it builds."""
from sources.base import Tenant
from sources.jira import JiraConnector, adf_to_markdown

TENANT = Tenant("acme", "x.atlassian.net")


def text(value, *marks):
    return {"type": "text", "text": value, "marks": [{"type": m} for m in marks]}


def test_adf_paragraphs_marks_and_links():
    doc = {"type": "doc", "version": 1, "content": [
        {"type": "paragraph", "content": [text("Run "), text("SHOW PROCESSLIST", "code"), text(" now", "strong")]},
        {"type": "paragraph", "content": [{"type": "text", "text": "docs", "marks": [
            {"type": "link", "attrs": {"href": "https://example.com"}}]}]}]}
    assert adf_to_markdown(doc) == "Run `SHOW PROCESSLIST`**" + " now**\n\n[docs](https://example.com)"


def test_adf_lists_headings_and_code_blocks():
    doc = {"type": "doc", "content": [
        {"type": "heading", "attrs": {"level": 2}, "content": [text("Steps")]},
        {"type": "orderedList", "content": [
            {"type": "listItem", "content": [{"type": "paragraph", "content": [text("one")]}]},
            {"type": "listItem", "content": [{"type": "paragraph", "content": [text("two")]}]}]},
        {"type": "codeBlock", "attrs": {"language": "sql"}, "content": [text("SELECT 1;")]}]}
    assert adf_to_markdown(doc) == "## Steps\n\n1. one\n2. two\n\n```sql\nSELECT 1;\n```"


def test_adf_empty_and_unknown_nodes():
    assert adf_to_markdown(None) == ""
    assert adf_to_markdown({"type": "doc", "content": [{"type": "panel", "content": [
        {"type": "paragraph", "content": [text("note")]}]}]}) == "note"


def issue(key, summary="Lock wait", updated="2026-12-24T10:00:00.000+0000"):
    return {"key": key, "fields": {
        "summary": summary, "issuetype": {"name": "Task"}, "status": {"name": "To Do"}, "resolution": None,
        "priority": {"name": "Medium"}, "labels": ["seed-DBRE-104", "aurora-mysql"], "components": [],
        "created": "2026-12-24T09:00:00.000+0000", "updated": updated,
        "description": {"type": "doc", "content": [{"type": "paragraph", "content": [text("ERROR 1205")]}]}}}


FIELDS_REPLY = [{"id": "customfield_10050", "name": "Root cause", "custom": True},
                {"id": "customfield_10051", "name": "Other", "custom": True}]


def paragraph(value):
    return {"type": "doc", "content": [{"type": "paragraph", "content": [text(value)]}]}


def comment(author, created, value):
    return {"author": {"displayName": author}, "created": created, "body": paragraph(value)}


class FakeSession:
    def __init__(self, pages, gets=None, timezone="UTC"):
        self.pages, self.calls, self.gets, self.get_urls = pages, [], gets or {}, []
        self.gets.setdefault("/myself", {"timeZone": timezone})

    def get(self, url, auth, timeout):
        self.get_urls.append(url)
        reply = FIELDS_REPLY if url.endswith("/field") else self.gets[url.rsplit("/rest/api/3", 1)[1]]

        class Response:
            def raise_for_status(self): pass
            def json(self): return reply
        return Response()

    def post(self, url, auth, json, timeout):
        self.calls.append(json)
        page = self.pages[len(self.calls) - 1]

        class Response:
            def raise_for_status(self): pass
            def json(self): return page
        return Response()


def connector(pages, gets=None, timezone="UTC"):
    session = FakeSession(pages, gets, timezone)
    return JiraConnector("https://x.atlassian.net/", "me@example.com", "token", "DBRE", session), session


def test_full_load_follows_next_page_tokens():
    jira, session = connector([{"issues": [issue("DBRE-3")], "nextPageToken": "t2"}, {"issues": [issue("DBRE-4")]}])
    docs = jira.seed_full(TENANT)
    assert [d.doc_id for d in docs] == ["acme:jira:DBRE-3", "acme:jira:DBRE-4"]
    assert session.calls[0]["jql"] == "project = DBRE ORDER BY updated ASC"
    assert session.calls[1]["nextPageToken"] == "t2"


def test_since_adds_an_updated_filter():
    jira, session = connector([{"issues": []}])
    list(jira.fetch(TENANT, "2026-12-24 09:55"))
    assert session.calls[0]["jql"] == 'project = DBRE AND updated >= "2026-12-24 09:55" ORDER BY updated ASC'


def test_issue_becomes_a_normalised_document():
    jira, _ = connector([{"issues": [issue("DBRE-3", "Lock wait")]}])
    doc = jira.seed_full(TENANT)[0]
    assert doc.title == "DBRE-3: Lock wait" and doc.body_text == "ERROR 1205" and doc.category == "Task"
    assert doc.url == "https://x.atlassian.net/browse/DBRE-3" and doc.lifecycle == "active"
    assert doc.metadata["labels"] == ["aurora-mysql", "seed-DBRE-104"] and doc.updated_at.year == 2026


def test_body_has_problem_root_cause_and_comments_in_time_order():
    full = issue("DBRE-3")
    full["fields"]["customfield_10050"] = paragraph("Unindexed UPDATE in a batch job")
    full["fields"]["comment"] = {"total": 2, "comments": [
        comment("app-team", "2026-12-24T12:00:00.000+0000", "Index added."),
        comment("dbre-oncall", "2026-12-23T08:00:00.000+0000", "Lock waits seen.")]}
    body = connector([{"issues": [full]}])[0].seed_full(TENANT)[0].body_text
    assert body == ("ERROR 1205\n\n## Root cause\n\nUnindexed UPDATE in a batch job\n\n## Comments\n\n"
                    "**dbre-oncall, 2026-12-23:** Lock waits seen.\n\n**app-team, 2026-12-24:** Index added.")


def test_a_cut_short_comment_page_is_completed_from_the_comment_endpoint():
    cut = issue("DBRE-3")
    cut["fields"]["comment"] = {"total": 2, "comments": [comment("a", "2026-12-23T08:00:00.000+0000", "first")]}
    both = {"comments": [comment("a", "2026-12-23T08:00:00.000+0000", "first"),
                         comment("b", "2026-12-24T08:00:00.000+0000", "second")]}
    jira, session = connector([{"issues": [cut]}], {"/issue/DBRE-3/comment": both})
    body = jira.seed_full(TENANT)[0].body_text
    assert body.endswith("**b, 2026-12-24:** second") and any(u.endswith("/DBRE-3/comment") for u in session.get_urls)


def test_a_comment_or_root_cause_edit_changes_the_hash():
    plain = connector([{"issues": [issue("DBRE-3")]}])[0].seed_full(TENANT)[0].content_hash
    edited = issue("DBRE-3")
    edited["fields"]["comment"] = {"total": 1, "comments": [comment("a", "2026-12-24T08:00:00.000+0000", "new note")]}
    assert connector([{"issues": [edited]}])[0].seed_full(TENANT)[0].content_hash != plain


def test_the_search_asks_for_the_root_cause_field():
    jira, session = connector([{"issues": []}])
    list(jira.fetch(TENANT, None))
    assert "customfield_10050" in session.calls[0]["fields"] and "comment" in session.calls[0]["fields"]


def test_the_cursor_is_converted_to_the_jira_users_timezone_for_jql():
    jira, session = connector([{"issues": []}], timezone="America/Los_Angeles")
    list(jira.fetch(TENANT, "2026-12-24T18:00:00+00:00"))   # 10:00 in Los Angeles in December
    assert 'updated >= "2026-12-24 10:00"' in session.calls[0]["jql"]


def test_incremental_sync_starts_before_the_cursor_by_the_overlap_window():
    jira, session = connector([{"issues": [issue("DBRE-3")]}])
    docs = jira.sync_incremental(TENANT, "2026-12-24T10:00:00+00:00", overlap_minutes=15)
    assert [d.doc_id for d in docs] == ["acme:jira:DBRE-3"]
    assert 'updated >= "2026-12-24 09:45"' in session.calls[0]["jql"] and jira.scope == "DBRE"


def test_list_ids_returns_every_key_without_bodies():
    jira, session = connector([{"issues": [issue("DBRE-3"), issue("DBRE-4")], "nextPageToken": "t2"}, {"issues": [issue("DBRE-9")]}])
    assert jira.list_ids(TENANT) == {"DBRE-3", "DBRE-4", "DBRE-9"}
    assert session.calls[0]["fields"] == ["summary"] and session.calls[1]["nextPageToken"] == "t2"
