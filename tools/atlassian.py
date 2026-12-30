"""Shared by the Atlassian seeding tools: login from .env, the one-project guard, and small text helpers."""
import re

import requests
from dotenv import dotenv_values

from secret_resolver import env_secret

ALLOWED_PROJECT = "DBRE"  # Jira project key and Confluence space key; the AI project and space hold real work


def guard(project: str) -> None:
    if project != ALLOWED_PROJECT:
        raise SystemExit(f"Refusing to touch {project!r}; only {ALLOWED_PROJECT} is allowed.")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def adf(text: str) -> dict:
    """Plain text to Atlassian Document Format, one paragraph per line."""
    paragraphs = [{"type": "paragraph", "content": [{"type": "text", "text": line}]} for line in text.split("\n") if line]
    return {"type": "doc", "version": 1, "content": paragraphs}


class Atlassian:
    """One call method for any Atlassian Cloud REST path; a failed call stops the script with Jira's own message."""

    def __init__(self):
        env = dotenv_values(".env")
        self.base = env["ATLASSIAN_BASE_URL"].rstrip("/")
        self.auth = (env["ATLASSIAN_EMAIL"], env_secret("ATLASSIAN_API_TOKEN", env))

    def call(self, method: str, path: str, **kwargs) -> dict | list:
        """`path` starts at the site root, e.g. /rest/api/3/field or /wiki/api/v2/pages."""
        response = requests.request(method, f"{self.base}{path}", auth=self.auth, timeout=20, **kwargs)
        if not response.ok:
            raise SystemExit(f"{method} {path} failed: {response.status_code} {response.text[:300]}")
        return response.json() if response.content else {}
