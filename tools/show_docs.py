"""Read-only: load a whole source through its connector and print what the pipeline would receive."""
import argparse

from dotenv import dotenv_values

from secret_resolver import env_secret
from sources.base import Tenant
from sources.confluence import ConfluenceConnector
from sources.jira import JiraConnector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", choices=["jira", "confluence"], default="jira")
    parser.add_argument("--project", default="DBRE", help="Jira project key or Confluence space key")
    parser.add_argument("--show", default=None, help="print the full body of one document: an issue key or a page id")
    args = parser.parse_args()
    env = dotenv_values(".env")
    connect = JiraConnector if args.source == "jira" else ConfluenceConnector
    connector = connect(env["ATLASSIAN_BASE_URL"], env["ATLASSIAN_EMAIL"], env_secret("ATLASSIAN_API_TOKEN", env), args.project)
    docs = connector.seed_full(Tenant("acme", env["ATLASSIAN_BASE_URL"]))
    for doc in docs:
        print(f"{doc.doc_id:26} {doc.category:9} {doc.content_hash[:10]}  {doc.title[:64]}")
        if args.show and doc.doc_id.endswith(f":{args.show}"):
            print("\n" + doc.body_text + "\n")
    print(f"\n{len(docs)} documents")


if __name__ == "__main__":
    main()
