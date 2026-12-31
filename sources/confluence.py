"""Confluence Cloud connector: full load of one space (REST v2), storage format (XHTML) to markdown."""
from html.parser import HTMLParser
from typing import Iterator

import requests

from sources.base import Cursor, SourceDocument, Tenant, with_overlap
from sources.jira import parse_time

KINDS = ("how_to", "standard", "supporting")  # the document categories of the design; a label picks one


class _Markdown(HTMLParser):
    """Storage format to markdown: headings, paragraphs, lists, bold, italic, code, links and simple tables.
    Macros (ac:*) and other unknown tags are dropped but their text is kept."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.lists: list[str] = []
        self.href: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in ("p", "div", "table"):
            self.out.append("\n\n")
        elif tag in ("ul", "ol"):
            self.lists.append(tag)
            self.out.append("\n")
        elif tag == "li":
            self.out.append("\n" + "  " * (len(self.lists) - 1) + ("1. " if self.lists and self.lists[-1] == "ol" else "- "))
        elif tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag == "code":
            self.out.append("`")
        elif tag == "pre":
            self.out.append("\n\n```\n")
        elif tag == "br":
            self.out.append("\n")
        elif tag == "tr":
            self.out.append("\n| ")
        elif tag == "a":
            self.href.append(dict(attrs).get("href", ""))
            self.out.append("[")

    def handle_endtag(self, tag):
        if tag in ("strong", "b"):
            self.out.append("**")
        elif tag in ("em", "i"):
            self.out.append("*")
        elif tag == "code":
            self.out.append("`")
        elif tag == "pre":
            self.out.append("\n```\n")
        elif tag in ("ul", "ol") and self.lists:
            self.lists.pop()
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag == "a":
            href = self.href.pop() if self.href else ""
            self.out.append(f"]({href})" if href else "]")

    def handle_data(self, data):
        self.out.append(data)


def storage_to_markdown(storage: str) -> str:
    parser = _Markdown()
    parser.feed(storage or "")
    text = "".join(parser.out)
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned, blank = [], 0
    for line in lines:
        blank = blank + 1 if not line else 0
        if blank <= 1:
            cleaned.append(line)
    return "\n".join(cleaned).strip()


class ConfluenceConnector:
    source = "confluence"

    def __init__(self, base_url: str, email: str, api_token: str, space_key: str, session=None):
        self.base_url = base_url.rstrip("/")
        self.space_key = space_key
        self.scope = space_key
        self.auth = (email, api_token)
        self.session = session or requests

    def _get(self, path: str, params: dict | None = None) -> dict:
        response = self.session.get(f"{self.base_url}{path}", auth=self.auth, params=params, timeout=20)
        response.raise_for_status()
        return response.json()

    def _space_id(self) -> str:
        spaces = self._get("/wiki/api/v2/spaces", {"keys": self.space_key})["results"]
        if not spaces:
            raise ValueError(f"No Confluence space with key {self.space_key}")
        return spaces[0]["id"]

    def fetch(self, tenant: Tenant, since: Cursor | None) -> Iterator[SourceDocument]:
        """Pages whose latest version is at or after `since` (an ISO timestamp), or every page when it is None."""
        path, params = f"/wiki/api/v2/spaces/{self._space_id()}/pages", {"body-format": "storage", "limit": 50}
        while path:
            data = self._get(path, params)
            for page in data["results"]:
                if since is None or parse_time(page["version"]["createdAt"]) >= parse_time(since):
                    yield self.to_document(tenant, page)
            path, params = data.get("_links", {}).get("next"), None

    def fetch_one(self, tenant: Tenant, page_id: str) -> SourceDocument:
        """The current state of one page (a live point check, build tracker A6b); raises on a network or HTTP error."""
        return self.to_document(tenant, self._get(f"/wiki/api/v2/pages/{page_id}", {"body-format": "storage"}))

    def to_document(self, tenant: Tenant, page: dict) -> SourceDocument:
        labels = sorted(label["name"] for label in self._get(f"/wiki/api/v2/pages/{page['id']}/labels")["results"])
        comments = self._get(f"/wiki/api/v2/pages/{page['id']}/footer-comments", {"body-format": "storage"})["results"]
        body = storage_to_markdown(page["body"]["storage"]["value"])
        notes = [f"- {storage_to_markdown(c['body']['storage']['value'])} ({c['version']['createdAt'][:10]})"
                 for c in sorted(comments, key=lambda c: c["version"]["createdAt"])]
        if notes:
            body += "\n\n## Comments\n\n" + "\n".join(notes)
        return SourceDocument.build(
            tenant.tenant_id, self.source, page["id"], content_type="confluence_page",
            category=next((label for label in labels if label in KINDS), "supporting"), title=page["title"],
            body_text=body, url=f"{self.base_url}/wiki{page['_links']['webui']}",
            updated_at=parse_time(page["version"]["createdAt"]),
            metadata={"labels": labels, "version": page["version"]["number"], "space": self.space_key,
                      "status": page.get("status", "current")})

    def seed_full(self, tenant: Tenant) -> list[SourceDocument]:
        return list(self.fetch(tenant, None))

    def sync_incremental(self, tenant: Tenant, since: Cursor, overlap_minutes: int = 15) -> list[SourceDocument]:
        """Pages whose latest version is after the cursor, minus the overlap window. The page list is read in full and
        filtered here, so a change is never missed; sorting by date and stopping early is a later optimisation."""
        return list(self.fetch(tenant, with_overlap(since, overlap_minutes)))

    def list_ids(self, tenant: Tenant) -> set[str]:
        """Every current page id of the space, no bodies: what to compare with the store to find deleted pages."""
        ids, path, params = set(), f"/wiki/api/v2/spaces/{self._space_id()}/pages", {"limit": 250}
        while path:
            data = self._get(path, params)
            ids |= {page["id"] for page in data["results"]}
            path, params = data.get("_links", {}).get("next"), None
        return ids
