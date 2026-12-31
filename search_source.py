"""One searchable table, as the graph and the gate see it. Generic: a pack lists its own sources."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SearchSource:
    """One searchable table. The graph runs one parallel search per entry, so a new table is a new entry here.

    The gate fields say how the gate sees the table: the metadata key that holds a record's ID, the heading and
    the ID label in the gate prompt, how many records it may approve (None: any number) and the rule it applies."""
    name: str                # key in IncidentState.hits and in RelevanceCheck.approvals
    table: str
    search_mode: str
    top_k: int
    rerank: bool = False     # cross-encoder over an over-fetched candidate list (needs reranker.fetch_k >= top_k)
    category: str | None = None   # search only records of this category (Postgres only)
    chunked: bool = False    # the table holds leaves: fetch retrieval.context.fetch_k, widen, group into top_k documents
    id_key: str = "record_id"
    heading: str = ""        # gate prompt heading; empty: the name
    id_label: str = "ID"
    max_approved: int | None = None
    optional: bool = False   # a checkbox source: searched only when the request names it (API contract, build tracker A8)
    rule: str = "Return ONLY the IDs from these candidates that genuinely solve the specific database engine and symptom."
