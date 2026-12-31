"""Jira Cloud connector: full load of one project (REST v3), Atlassian Document Format to markdown."""
from datetime import datetime, timezone
from typing import Iterator
from zoneinfo import ZoneInfo

import requests

from sources.base import Cursor, SourceDocument, Tenant, with_overlap

FIELDS = ["summary", "description", "labels", "status", "resolution", "issuetype", "priority", "components",
          "created", "updated", "comment"]
ROOT_CAUSE_FIELD = "Root cause"  # custom field, looked up by name because its id differs per site


def adf_to_markdown(node: dict | None) -> str:
    """Convert an Atlassian Document Format tree to markdown; unknown node types keep their text."""
    if not node:
        return ""
    return _block(node).strip()


def _inline(node: dict) -> str:
    kind = node.get("type")
    if kind == "text":
        text = node.get("text", "")
        for mark in node.get("marks", []):
            if mark["type"] == "code":
                text = f"`{text}`"
            elif mark["type"] == "strong":
                text = f"**{text}**"
            elif mark["type"] == "em":
                text = f"*{text}*"
            elif mark["type"] == "link":
                text = f"[{text}]({mark['attrs']['href']})"
        return text
    if kind == "hardBreak":
        return "\n"
    if kind == "mention":
        return node.get("attrs", {}).get("text", "")
    if kind in ("inlineCard", "emoji"):
        attrs = node.get("attrs", {})
        return attrs.get("url") or attrs.get("text") or attrs.get("shortName", "")
    return "".join(_inline(child) for child in node.get("content", []))


def _block(node: dict, indent: str = "") -> str:
    kind, children = node.get("type"), node.get("content", [])
    if kind == "doc":
        return "\n\n".join(filter(None, (_block(child) for child in children)))
    if kind == "paragraph":
        return indent + "".join(_inline(child) for child in children)
    if kind == "heading":
        return "#" * node["attrs"]["level"] + " " + "".join(_inline(child) for child in children)
    if kind == "codeBlock":
        return f"```{node.get('attrs', {}).get('language', '')}\n" + "".join(_inline(c) for c in children) + "\n```"
    if kind == "blockquote":
        return "\n".join("> " + line for line in "\n\n".join(_block(c) for c in children).split("\n"))
    if kind in ("bulletList", "orderedList"):
        lines = []
        for number, item in enumerate(children, 1):
            marker = f"{number}." if kind == "orderedList" else "-"
            parts = [_block(child, indent + "  ") for child in item.get("content", [])]
            lines.append(f"{indent}{marker} " + "\n".join(parts).strip())
        return "\n".join(lines)
    if kind == "rule":
        return "---"
    return "".join(_inline(child) if child.get("type") in ("text", "hardBreak", "mention") else _block(child)
                   for child in children)


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


class JiraConnector:
    source = "jira"

    def __init__(self, base_url: str, email: str, api_token: str, project: str, session=None):
        self.base_url = base_url.rstrip("/")
        self.project = project
        self.scope = project
        self._timezone: str | None = None
        self.auth = (email, api_token)
        self.session = session or requests
        self._root_cause_id: str | None = None

    def root_cause_field_id(self) -> str:
        """Id of the custom field named "Root cause", or "" when the site has none."""
        if self._root_cause_id is None:
            response = self.session.get(f"{self.base_url}/rest/api/3/field", auth=self.auth, timeout=20)
            response.raise_for_status()
            ids = [f["id"] for f in response.json() if f["name"] == ROOT_CAUSE_FIELD and f.get("custom")]
            self._root_cause_id = ids[0] if ids else ""
        return self._root_cause_id

    def comments(self, issue: dict) -> list[dict]:
        """Every comment on the issue; the search result carries a page, so fetch the rest when it is cut short."""
        page = issue["fields"].get("comment") or {}
        if page.get("total", 0) <= len(page.get("comments", [])):
            return page.get("comments", [])
        response = self.session.get(f"{self.base_url}/rest/api/3/issue/{issue['key']}/comment", auth=self.auth,
                                    timeout=20)
        response.raise_for_status()
        return response.json()["comments"]

    def body_text(self, issue: dict) -> str:
        """Problem, then root cause, then the work log in time order, each comment with its author and date."""
        fields = issue["fields"]
        parts = [adf_to_markdown(fields.get("description"))]
        root_cause = adf_to_markdown(fields.get(self.root_cause_field_id())) if self.root_cause_field_id() else ""
        if root_cause:
            parts.append(f"## Root cause\n\n{root_cause}")
        comments = sorted(self.comments(issue), key=lambda c: c["created"])
        if comments:
            entries = [f"**{c['author']['displayName']}, {c['created'][:10]}:** {adf_to_markdown(c['body'])}"
                       for c in comments]
            parts.append("## Comments\n\n" + "\n\n".join(entries))
        return "\n\n".join(filter(None, parts))

    def fetch(self, tenant: Tenant, since: Cursor | None) -> Iterator[SourceDocument]:
        jql = f"project = {self.project}" + (f' AND updated >= "{self.jql_time(since)}"' if since else "") + " ORDER BY updated ASC"
        token = None
        while True:
            fields = FIELDS + ([self.root_cause_field_id()] if self.root_cause_field_id() else [])
            payload = {"jql": jql, "fields": fields, "maxResults": 50}
            if token:
                payload["nextPageToken"] = token
            response = self.session.post(f"{self.base_url}/rest/api/3/search/jql", auth=self.auth, json=payload,
                                         timeout=20)
            response.raise_for_status()
            data = response.json()
            for issue in data["issues"]:
                yield self.to_document(tenant, issue)
            token = data.get("nextPageToken")
            if not token:
                return

    def to_document(self, tenant: Tenant, issue: dict) -> SourceDocument:
        fields = issue["fields"]
        resolution = fields.get("resolution") or {}
        priority = fields.get("priority") or {}
        return SourceDocument.build(
            tenant.tenant_id, self.source, issue["key"], content_type="jira_issue",
            category=fields["issuetype"]["name"], title=f"{issue['key']}: {fields['summary']}",
            body_text=self.body_text(issue), url=f"{self.base_url}/browse/{issue['key']}",
            updated_at=parse_time(fields["updated"]),
            metadata={"status": fields["status"]["name"], "resolution": resolution.get("name", ""),
                      "priority": priority.get("name", ""), "labels": sorted(fields.get("labels", [])),
                      "components": sorted(c["name"] for c in fields.get("components", [])),
                      "created": fields["created"]})

    def fetch_one(self, tenant: Tenant, key: str) -> SourceDocument:
        """The current state of one issue (a live point check, build tracker A6b); raises on a network or HTTP error."""
        fields = FIELDS + ([self.root_cause_field_id()] if self.root_cause_field_id() else [])
        response = self.session.get(f"{self.base_url}/rest/api/3/issue/{key}", auth=self.auth,
                                    params={"fields": ",".join(fields)}, timeout=20)
        response.raise_for_status()
        return self.to_document(tenant, response.json())

    def jql_time(self, since: Cursor) -> str:
        """JQL reads "yyyy-MM-dd HH:mm" in the timezone of the user whose token we use, not in UTC, so the cursor is
        converted. Reading it from the account avoids a silent gap of hours when the account is not on UTC."""
        if self._timezone is None:
            response = self.session.get(f"{self.base_url}/rest/api/3/myself", auth=self.auth, timeout=20)
            response.raise_for_status()
            self._timezone = response.json().get("timeZone") or "UTC"
        moment = datetime.fromisoformat(since)
        moment = moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(ZoneInfo(self._timezone)).strftime("%Y-%m-%d %H:%M")

    def seed_full(self, tenant: Tenant) -> list[SourceDocument]:
        return list(self.fetch(tenant, None))

    def sync_incremental(self, tenant: Tenant, since: Cursor, overlap_minutes: int = 15) -> list[SourceDocument]:
        """Issues updated since the cursor, minus the overlap window. A comment or a status change moves `updated`."""
        return list(self.fetch(tenant, with_overlap(since, overlap_minutes)))

    def list_ids(self, tenant: Tenant) -> set[str]:
        """Every issue key of the project, no bodies: what to compare with the store to find deleted issues."""
        keys, token = set(), None
        while True:
            payload = {"jql": f"project = {self.project} ORDER BY key ASC", "fields": ["summary"], "maxResults": 100}
            if token:
                payload["nextPageToken"] = token
            response = self.session.post(f"{self.base_url}/rest/api/3/search/jql", auth=self.auth, json=payload, timeout=20)
            response.raise_for_status()
            data = response.json()
            keys |= {issue["key"] for issue in data["issues"]}
            token = data.get("nextPageToken")
            if not token:
                return keys
