"""Read-only: load the whole DBRE Jira project through JiraConnector and print what the pipeline would receive."""
import argparse

from dotenv import dotenv_values

from sources.base import Tenant
from sources.jira import JiraConnector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default="DBRE")
    parser.add_argument("--show", default=None, help="print the full body of one issue key, e.g. DBRE-3")
    args = parser.parse_args()
    env = dotenv_values(".env")
    connector = JiraConnector(env["ATLASSIAN_BASE_URL"], env["ATLASSIAN_EMAIL"], env["ATLASSIAN_API_TOKEN"], args.project)
    docs = connector.seed_full(Tenant("acme", env["ATLASSIAN_BASE_URL"]))
    for doc in docs:
        print(f"{doc.doc_id:22} {doc.category:8} {doc.metadata['status']:12} {doc.content_hash[:10]}  {doc.title[:70]}")
        if args.show and doc.doc_id.endswith(f":{args.show}"):
            print("\n" + doc.body_text + "\n")
    print(f"\n{len(docs)} documents")


if __name__ == "__main__":
    main()
