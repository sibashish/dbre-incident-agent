"""Write the seed tickets into the DBRE Jira project the way people use Jira. Dry run unless --apply is given.

Description = the problem. Root cause = a custom field named "Root cause" (create it once in Jira, a multi-line text
field on the project's screens). The work log, including the final fix, = comments. Resolved and closed tickets are
moved to Done. Engine, severity and category become labels. Jira assigns its own issue keys, so each seed key is kept
as the label `seed-<KEY>`: a ticket whose label already exists is skipped, and `--delete` finds the seeded tickets by
that label. Only the project in ALLOWED_PROJECT is ever touched.

    python -m tools.populate_sources                  # dry run: what would be created
    python -m tools.populate_sources --apply          # create
    python -m tools.populate_sources --delete         # dry run: which seeded tickets would be deleted
    python -m tools.populate_sources --delete --apply # delete them (cannot be undone)
"""
import argparse
import re

import requests
from dotenv import dotenv_values

from seed_data import TICKETS

ALLOWED_PROJECT = "DBRE"
ROOT_CAUSE_FIELD = "Root cause"
POISONED_KEYS = {"DBRE-310"}  # prompt-injection test ticket; stays out of the real site unless --include-poisoned
DONE_STATUSES = {"Resolved", "Closed"}


def adf(text: str) -> dict:
    """Plain text to Atlassian Document Format, one paragraph per line."""
    paragraphs = [{"type": "paragraph", "content": [{"type": "text", "text": line}]} for line in text.split("\n") if line]
    return {"type": "doc", "version": 1, "content": paragraphs}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def labels_for(ticket: dict) -> list[str]:
    return [f"seed-{ticket['key']}", ticket["category"], f"sev-{ticket['severity']}", f"engine-{slug(ticket['engine'])}"]


def comments_for(ticket: dict) -> list[str]:
    comments = list(ticket["comments"])
    if ticket["status"] in DONE_STATUSES:
        comments.append(f"dbre-oncall: Final fix ({ticket['resolution']}): {ticket['resolution_steps']}")
    return comments


def issue_payload(ticket: dict, project: str, root_cause_id: str) -> dict:
    return {"fields": {"project": {"key": project}, "issuetype": {"name": "Task"}, "summary": ticket["summary"],
                       "description": adf(ticket["description"]), root_cause_id: adf(ticket["root_cause"]),
                       "labels": labels_for(ticket)}}


class Jira:
    def __init__(self, base: str, auth: tuple):
        self.base, self.auth = base, auth

    def call(self, method: str, path: str, **kwargs) -> dict:
        response = requests.request(method, f"{self.base}/rest/api/3{path}", auth=self.auth, timeout=20, **kwargs)
        if not response.ok:
            raise SystemExit(f"{method} {path} failed: {response.status_code} {response.text[:300]}")
        return response.json() if response.content else {}

    def root_cause_field_id(self) -> str:
        ids = [f["id"] for f in self.call("GET", "/field") if f["name"] == ROOT_CAUSE_FIELD and f.get("custom")]
        if not ids:
            raise SystemExit(f'No custom field named "{ROOT_CAUSE_FIELD}". In Jira: Settings > Work items > Fields > '
                             "Create custom field > Paragraph (supports rich text), and add it to the DBRE screens.")
        return ids[0]

    def seeded_issues(self, project: str) -> dict[str, str]:
        """Seed label -> issue key, for every issue in the project that carries a seed-* label."""
        found, token = {}, None
        while True:
            payload = {"jql": f"project = {project}", "fields": ["labels"], "maxResults": 100}
            if token:
                payload["nextPageToken"] = token
            data = self.call("POST", "/search/jql", json=payload)
            for issue in data["issues"]:
                for label in issue["fields"]["labels"]:
                    if label.startswith("seed-"):
                        found[label] = issue["key"]
            token = data.get("nextPageToken")
            if not token:
                return found

    def move_to_done(self, key: str) -> None:
        transitions = self.call("GET", f"/issue/{key}/transitions")["transitions"]
        done = [t for t in transitions if t["to"]["statusCategory"]["key"] == "done"]
        if done:
            self.call("POST", f"/issue/{key}/transitions", json={"transition": {"id": done[0]["id"]}})


def create(jira: Jira, project: str, tickets: list[dict], apply: bool) -> None:
    present = jira.seeded_issues(project)
    root_cause_id = jira.root_cause_field_id()
    created = skipped = 0
    for ticket in tickets:
        if f"seed-{ticket['key']}" in present:
            skipped += 1
            print(f"skip    {ticket['key']}: already in {project} as {present[f'seed-{ticket['key']}']}")
            continue
        done = ticket["status"] in DONE_STATUSES
        print(f"{'create' if apply else 'would create'}  {ticket['key']}: {ticket['summary'][:60]} "
              f"[{len(comments_for(ticket))} comments, {'Done' if done else 'open'}]")
        if apply:
            key = jira.call("POST", "/issue", json=issue_payload(ticket, project, root_cause_id))["key"]
            for comment in comments_for(ticket):
                jira.call("POST", f"/issue/{key}/comment", json={"body": adf(comment)})
            if done:
                jira.move_to_done(key)
        created += 1
    print(f"\n{'Created' if apply else 'Dry run: would create'} {created}, skipped {skipped}.")


def delete(jira: Jira, project: str, apply: bool) -> None:
    seeded = jira.seeded_issues(project)
    for label, key in sorted(seeded.items(), key=lambda item: int(item[1].split("-")[1])):
        print(f"{'delete' if apply else 'would delete'}  {key}  ({label})")
        if apply:
            jira.call("DELETE", f"/issue/{key}")
    print(f"\n{'Deleted' if apply else 'Dry run: would delete'} {len(seeded)} seeded issues; others are untouched.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default=ALLOWED_PROJECT)
    parser.add_argument("--apply", action="store_true", help="make the changes (default is a dry run)")
    parser.add_argument("--delete", action="store_true", help="delete the seeded tickets instead of creating them")
    parser.add_argument("--include-poisoned", action="store_true")
    args = parser.parse_args()
    if args.project != ALLOWED_PROJECT:
        raise SystemExit(f"Refusing to touch project {args.project!r}; only {ALLOWED_PROJECT} is allowed.")

    env = dotenv_values(".env")
    jira = Jira(env["ATLASSIAN_BASE_URL"].rstrip("/"), (env["ATLASSIAN_EMAIL"], env["ATLASSIAN_API_TOKEN"]))
    if args.delete:
        delete(jira, args.project, args.apply)
    else:
        tickets = [t for t in TICKETS if args.include_poisoned or t["key"] not in POISONED_KEYS]
        create(jira, args.project, tickets, args.apply)


if __name__ == "__main__":
    main()
