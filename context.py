"""Query-time context for chunked documents: "search small, send bigger".

Both strategies work on sentence ranges. A window widens a matched leaf by N sentences each side; auto-merge widens
the matched leaves of a parent to the parent's whole range when more than `merge_ratio` of its leaves matched.
Overlapping ranges are joined, so any combination sends each passage once, and the text is read from the
sentence index. Hits that are not leaves (tickets) pass through unchanged.
"""
from collections import defaultdict
from typing import Callable

from config import ContextConfig

GAP_MARKER = "\n[...]\n"

SentenceLookup = Callable[[str, int, int], list[str]]  # (doc_id, first, last) -> sentences, in order


def widen(leaves: list[dict], cfg: ContextConfig) -> list[tuple[int, int]]:
    """The sentence range each matched leaf of one document contributes, before overlapping ranges are joined."""
    ranges = []
    merged_parents = set()
    if "auto_merge" in cfg.strategies:
        by_parent = defaultdict(list)
        for leaf in leaves:
            by_parent[leaf["metadata"]["parent_id"]].append(leaf)
        for parent_id, matched in by_parent.items():
            meta = matched[0]["metadata"]
            if len(matched) / meta["parent_leaf_count"] > cfg.merge_ratio:
                ranges.append((meta["parent_start"], meta["parent_end"]))
                merged_parents.add(parent_id)
    margin = cfg.window if "sentence_window" in cfg.strategies else 0
    for leaf in leaves:
        if leaf["metadata"]["parent_id"] not in merged_parents:
            meta = leaf["metadata"]
            ranges.append((max(0, meta["sentence_start"] - margin), meta["sentence_end"] + margin))
    return ranges


def join_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Overlapping or touching ranges become one, in document order."""
    joined: list[list[int]] = []
    for first, last in sorted(ranges):
        if joined and first <= joined[-1][1] + 1:
            joined[-1][1] = max(joined[-1][1], last)
        else:
            joined.append([first, last])
    return [(first, last) for first, last in joined]


def build_context(hits: list[dict], cfg: ContextConfig, sentences: SentenceLookup, top_k: int) -> list[dict]:
    """One hit per document, best first: its content is the widened passages, its score the best leaf's."""
    if not any(hit["metadata"].get("level") == "leaf" for hit in hits):
        return hits
    by_doc: dict[str, list[dict]] = {}
    for hit in hits:
        by_doc.setdefault(hit["metadata"]["doc_id"], []).append(hit)   # hits arrive best first, so does by_doc
    results = []
    for doc_id, leaves in list(by_doc.items())[:top_k]:
        ranges = join_ranges(widen(leaves, cfg))
        passages = ["\n".join(sentences(doc_id, first, last)) for first, last in ranges]
        results.append({**leaves[0], "content": GAP_MARKER.join(passages),
                        "metadata": {**leaves[0]["metadata"], "context_ranges": [list(r) for r in ranges],
                                     "matched_leaves": len(leaves)}})
    return results
