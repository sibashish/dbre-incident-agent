"""build_context: sentence window, auto-merge and their combinations, on hits shaped like stored leaves."""
from config import ContextConfig
from context import GAP_MARKER, build_context, join_ranges

SENTENCES = {"doc1": [f"s{i}" for i in range(20)], "doc2": [f"t{i}" for i in range(10)]}


def lookup(doc_id, first, last):
    return SENTENCES[doc_id][first:last + 1]


def leaf(doc_id, start, end, parent_id, parent_span, siblings, score=0.9, n=0):
    return {"id": n, "title": doc_id, "category": "x", "content": "leaf", "score": score, "metadata": {
        "doc_id": doc_id, "level": "leaf", "chunk_id": f"{doc_id}#L{n}", "parent_id": parent_id,
        "parent_leaf_count": siblings, "parent_start": parent_span[0], "parent_end": parent_span[1],
        "sentence_start": start, "sentence_end": end}}


def cfg(strategies, window=2, ratio=0.5):
    return ContextConfig(strategies=strategies, window=window, merge_ratio=ratio, fetch_k=9)


def test_no_strategy_sends_the_matched_leaf_only():
    hits = [leaf("doc1", 4, 5, "P0", (0, 9), 4)]
    assert build_context(hits, cfg([]), lookup, top_k=3)[0]["content"] == "s4\ns5"


def test_window_adds_sentences_each_side_and_clamps_at_the_start():
    hits = [leaf("doc1", 1, 2, "P0", (0, 9), 4)]
    assert build_context(hits, cfg(["sentence_window"], window=2), lookup, 3)[0]["content"] == "s0\ns1\ns2\ns3\ns4"


def test_window_size_zero_equals_no_strategy():
    hits = [leaf("doc1", 4, 5, "P0", (0, 9), 4)]
    assert build_context(hits, cfg(["sentence_window"], window=0), lookup, 3)[0]["content"] == "s4\ns5"


def test_merge_replaces_leaves_by_the_parent_when_more_than_the_ratio_matched():
    hits = [leaf("doc1", 0, 2, "P0", (0, 9), 4, n=0), leaf("doc1", 3, 5, "P0", (0, 9), 4, n=1),
            leaf("doc1", 6, 7, "P0", (0, 9), 4, n=2)]            # 3 of 4 leaves: 0.75 > 0.5
    result = build_context(hits, cfg(["auto_merge"]), lookup, 3)[0]
    assert result["content"] == "\n".join(f"s{i}" for i in range(10)) and result["metadata"]["context_ranges"] == [[0, 9]]


def test_no_merge_at_or_below_the_ratio():
    hits = [leaf("doc1", 0, 2, "P0", (0, 9), 4, n=0), leaf("doc1", 3, 5, "P0", (0, 9), 4, n=1)]   # 2 of 4 = 0.5
    assert build_context(hits, cfg(["auto_merge"]), lookup, 3)[0]["content"] == "\n".join(f"s{i}" for i in range(6))
    assert build_context(hits, cfg(["auto_merge"], ratio=0.4), lookup, 3)[0]["metadata"]["context_ranges"] == [[0, 9]]


def test_combined_merges_where_hits_cluster_and_windows_the_rest():
    hits = [leaf("doc1", 0, 2, "P0", (0, 9), 3, n=0), leaf("doc1", 3, 5, "P0", (0, 9), 3, n=1),
            leaf("doc1", 14, 15, "P1", (10, 19), 4, n=3)]        # P0: 2 of 3 merge; P1: 1 of 4 gets a window
    result = build_context(hits, cfg(["auto_merge", "sentence_window"], window=1), lookup, 3)[0]
    assert result["metadata"]["context_ranges"] == [[0, 9], [13, 16]]
    assert result["content"].split(GAP_MARKER)[1] == "s13\ns14\ns15\ns16"


def test_overlapping_windows_are_joined_so_nothing_repeats():
    hits = [leaf("doc1", 2, 3, "P0", (0, 9), 4, n=0), leaf("doc1", 5, 6, "P0", (0, 9), 4, n=1)]
    result = build_context(hits, cfg(["sentence_window"], window=2), lookup, 3)[0]
    assert result["metadata"]["context_ranges"] == [[0, 8]] and result["content"].count("s4") == 1


def test_one_hit_per_document_best_first_and_capped_at_top_k():
    hits = [leaf("doc1", 0, 1, "P0", (0, 9), 4, 0.9, n=0), leaf("doc2", 0, 1, "Q0", (0, 9), 4, 0.8, n=1),
            leaf("doc1", 8, 9, "P0", (0, 9), 4, 0.7, n=2)]
    result = build_context(hits, cfg([]), lookup, top_k=3)
    assert [r["title"] for r in result] == ["doc1", "doc2"] and result[0]["score"] == 0.9
    assert result[0]["metadata"]["matched_leaves"] == 2
    assert len(build_context(hits, cfg([]), lookup, top_k=1)) == 1


def test_tickets_pass_through_unchanged():
    ticket = {"id": 1, "title": "T", "category": "x", "content": "whole", "score": 1, "metadata": {"jira_ref": "DBRE-1"}}
    assert build_context([ticket], cfg(["auto_merge", "sentence_window"]), lookup, 3) == [ticket]


def test_join_ranges_joins_touching_ranges_only():
    assert join_ranges([(5, 7), (0, 2), (3, 4), (10, 11)]) == [(0, 7), (10, 11)]
