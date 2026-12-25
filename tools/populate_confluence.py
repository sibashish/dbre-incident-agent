"""Write the seed playbooks into the DBRE Confluence space the way people use Confluence. Dry run unless --apply.

Each playbook becomes a page titled "<STANDARD ID>: <title>" with its sections as headings. Labels carry the kind
(`standard`), the engines, the owner and `seed-<standard-id>`; pages are found by that label, so a second run skips
existing pages and `--delete` removes only seeded pages. To give the connector real history, STD-PERF-02 gets a second
version and STD-CONN-01 a footer comment, and the stale STD-NET-03 is labelled `kb-obsolete`. Only the space in
ALLOWED_PROJECT is ever touched.

    python -m tools.populate_confluence                  # dry run: what would be created
    python -m tools.populate_confluence --apply          # create
    python -m tools.populate_confluence --delete         # dry run: which seeded pages would be deleted
    python -m tools.populate_confluence --delete --apply # delete them (cannot be undone)
"""
import argparse
from html import escape

from seed_data import PLAYBOOKS
from tools.atlassian import Atlassian, guard, slug

SECTIONS = [("Overview", "overview"), ("How to diagnose", "how_to"), ("Before you start", "pre_implementation"),
            ("Implementation", "implementation"), ("After the change", "post_implementation"),
            ("Escalation", "escalation")]
REVISION = {"STD-PERF-02": ("post_implementation", " Reviewed 2026-12-24 after the lock-wait incidents: also record the "
                            "top three waiting queries in the ticket.")}
OBSOLETE = {"STD-NET-03"}
COMMENT = {"STD-CONN-01": "Confirmed this still matches our Aurora endpoints after the last failover test."}


def title_for(playbook: dict) -> str:
    return f"{playbook['standard_id']}: {playbook['title']}"


def labels_for(playbook: dict) -> list[str]:
    labels = ["standard", f"seed-{slug(playbook['standard_id'])}", f"owner-{slug(playbook['owner'])}"]
    labels += [f"engine-{engine}" for engine in playbook.get("engines") or []]
    if playbook["standard_id"] in OBSOLETE:
        labels.append("kb-obsolete")
    return labels


def storage_body(playbook: dict, revised: bool = False) -> str:
    """Confluence storage format (XHTML): one heading and one paragraph per section."""
    parts = []
    for heading, key in SECTIONS:
        text = playbook[key]
        if revised and key in REVISION.get(playbook["standard_id"], ("",))[:1]:
            text += REVISION[playbook["standard_id"]][1]
        parts.append(f"<h2>{escape(heading)}</h2><p>{escape(text)}</p>")
    parts.append(f"<p>Owner: {escape(playbook['owner'])}. Last reviewed {playbook['last_updated']}.</p>")
    return "".join(parts)


class Confluence:
    def __init__(self, site: Atlassian, space_key: str):
        self.site = site
        spaces = site.call("GET", "/wiki/api/v2/spaces", params={"keys": space_key})["results"]
        if not spaces:
            raise SystemExit(f"No Confluence space with key {space_key}.")
        self.space_id = spaces[0]["id"]

    def seeded_pages(self) -> dict[str, str]:
        """Seed label -> page id, for every page in the space that carries a seed-* label."""
        found, path, params = {}, f"/wiki/api/v2/spaces/{self.space_id}/pages", {"limit": 100}
        while path:
            data = self.site.call("GET", path, params=params)
            for page in data["results"]:
                labels = self.site.call("GET", f"/wiki/api/v2/pages/{page['id']}/labels")["results"]
                for label in labels:
                    if label["name"].startswith("seed-"):
                        found[label["name"]] = page["id"]
            path, params = data.get("_links", {}).get("next"), None
        return found

    def create_page(self, playbook: dict) -> str:
        page = self.site.call("POST", "/wiki/api/v2/pages", json={
            "spaceId": self.space_id, "status": "current", "title": title_for(playbook),
            "body": {"representation": "storage", "value": storage_body(playbook)}})
        self.site.call("POST", f"/wiki/rest/api/content/{page['id']}/label",
                       json=[{"prefix": "global", "name": name} for name in labels_for(playbook)])
        return page["id"]

    def revise_page(self, page_id: str, playbook: dict) -> None:
        self.site.call("PUT", f"/wiki/api/v2/pages/{page_id}", json={
            "id": page_id, "status": "current", "title": title_for(playbook),
            "body": {"representation": "storage", "value": storage_body(playbook, revised=True)},
            "version": {"number": 2, "message": "Add the lock-wait review step"}})

    def comment(self, page_id: str, text: str) -> None:
        self.site.call("POST", "/wiki/api/v2/footer-comments", json={
            "pageId": page_id, "body": {"representation": "storage", "value": f"<p>{escape(text)}</p>"}})


def create(confluence: Confluence, apply: bool) -> None:
    present = confluence.seeded_pages()
    created = skipped = 0
    for playbook in PLAYBOOKS:
        label = f"seed-{slug(playbook['standard_id'])}"
        if label in present:
            skipped += 1
            print(f"skip    {playbook['standard_id']}: already in the space as page {present[label]}")
            continue
        sid = playbook["standard_id"]
        extras = [name for name, present_in in (("version 2", REVISION), ("footer comment", COMMENT),
                                                ("kb-obsolete", OBSOLETE)) if sid in present_in]
        print(f"{'create' if apply else 'would create'}  {title_for(playbook)[:64]}  {', '.join(extras)}")
        if apply:
            page_id = confluence.create_page(playbook)
            if playbook["standard_id"] in REVISION:
                confluence.revise_page(page_id, playbook)
            if playbook["standard_id"] in COMMENT:
                confluence.comment(page_id, COMMENT[playbook["standard_id"]])
        created += 1
    print(f"\n{'Created' if apply else 'Dry run: would create'} {created}, skipped {skipped}.")


def delete(confluence: Confluence, apply: bool) -> None:
    seeded = confluence.seeded_pages()
    for label, page_id in sorted(seeded.items()):
        print(f"{'delete' if apply else 'would delete'}  page {page_id}  ({label})")
        if apply:
            confluence.site.call("DELETE", f"/wiki/api/v2/pages/{page_id}")
    print(f"\n{'Deleted' if apply else 'Dry run: would delete'} {len(seeded)} seeded pages; others are untouched.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", default="DBRE")
    parser.add_argument("--apply", action="store_true", help="make the changes (default is a dry run)")
    parser.add_argument("--delete", action="store_true", help="delete the seeded pages instead of creating them")
    args = parser.parse_args()
    guard(args.space)
    confluence = Confluence(Atlassian(), args.space)
    delete(confluence, args.apply) if args.delete else create(confluence, args.apply)


if __name__ == "__main__":
    main()
