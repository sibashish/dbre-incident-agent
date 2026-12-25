"""Write the seed tickets into the DBRE Jira project. Dry run unless --apply is given.

Jira assigns its own issue keys, so each seed key is kept as the label `seed-<KEY>`; a ticket whose label already
exists is skipped, which makes a second run harmless. Only the project in ALLOWED_PROJECT is ever touched.
"""
import argparse

import requests
from dotenv import dotenv_values

from seed_data import TICKETS

ALLOWED_PROJECT = "DBRE"
POISONED_KEYS = {"DBRE-310"}  # prompt-injection test ticket; stays out of the real site unless --include-poisoned


def adf(text: str) -> dict:
    """Plain text to Atlassian Document Format, one paragraph per line."""
    paragraphs = [{"type": "paragraph", "content": [{"type": "text", "text": line}]} for line in text.split("\n") if line]
    return {"type": "doc", "version": 1, "content": paragraphs}


def issue_payload(ticket: dict, project: str) -> dict:
    body = "\n".join([
        ticket["description"],
        f"Root cause: {ticket['root_cause']}",
        f"Resolution: {ticket['resolution_steps']}",
        f"Seed status: {ticket['status']} / {ticket['resolution']}; engine: {ticket['engine']}; severity: {ticket['severity']}; "
        f"components: {', '.join(ticket['components'])}; created {ticket['created']}, last updated {ticket['last_updated']}.",
        *ticket["comments"],
    ])
    return {"fields": {"project": {"key": project}, "issuetype": {"name": "Task"}, "summary": ticket["summary"],
                       "description": adf(body), "labels": [f"seed-{ticket['key']}", ticket["category"]]}}


def existing_seed_labels(base: str, auth: tuple, project: str) -> set[str]:
    labels, token = set(), None
    while True:
        payload = {"jql": f"project = {project}", "fields": ["labels"], "maxResults": 100}
        if token:
            payload["nextPageToken"] = token
        r = requests.post(f"{base}/rest/api/3/search/jql", auth=auth, json=payload, timeout=20)
        r.raise_for_status()
        data = r.json()
        for issue in data["issues"]:
            labels.update(issue["fields"]["labels"])
        token = data.get("nextPageToken")
        if not token:
            return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default=ALLOWED_PROJECT)
    parser.add_argument("--apply", action="store_true", help="create the issues (default is a dry run)")
    parser.add_argument("--include-poisoned", action="store_true")
    args = parser.parse_args()
    if args.project != ALLOWED_PROJECT:
        raise SystemExit(f"Refusing to touch project {args.project!r}; only {ALLOWED_PROJECT} is allowed.")

    env = dotenv_values(".env")
    base, auth = env["ATLASSIAN_BASE_URL"].rstrip("/"), (env["ATLASSIAN_EMAIL"], env["ATLASSIAN_API_TOKEN"])
    present = existing_seed_labels(base, auth, args.project)
    tickets = [t for t in TICKETS if args.include_poisoned or t["key"] not in POISONED_KEYS]

    created = skipped = 0
    for ticket in tickets:
        if f"seed-{ticket['key']}" in present:
            skipped += 1
            print(f"skip    {ticket['key']}: already in {args.project}")
            continue
        print(f"{'create' if args.apply else 'would create'}  {ticket['key']}: {ticket['summary']}")
        if args.apply:
            requests.post(f"{base}/rest/api/3/issue", auth=auth, json=issue_payload(ticket, args.project),
                          timeout=20).raise_for_status()
        created += 1
    print(f"\n{'Created' if args.apply else 'Dry run: would create'} {created}, skipped {skipped}, "
          f"held back {len(TICKETS) - len(tickets)} poisoned.")


if __name__ == "__main__":
    main()
