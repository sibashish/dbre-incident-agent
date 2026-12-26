"""Chunker: tickets stay whole or split at comment boundaries; pages become heading-aware leaves in parents."""
from datetime import datetime

from chunking.strategies import ChunkConfig, chunk_document, count_tokens, split_sentences
from sources.base import SourceDocument


def make_doc(body: str, content_type: str = "confluence_page", title: str = "Lock waits runbook") -> SourceDocument:
    return SourceDocument.build("acme", "confluence", "1", content_type=content_type, category="how_to", title=title,
                                body_text=body, url="https://x.example/1", updated_at=datetime(2026, 12, 1))


def test_short_ticket_is_one_chunk_with_header():
    doc = make_doc("Queries hang.\n\n## Comments\n\n**Ann, 2026-12-01:** Killed the session.", "jira_issue",
                   "DBRE-104: Lock wait")
    chunks = chunk_document(doc).chunks
    assert len(chunks) == 1 and chunks[0].level == "ticket" and chunks[0].chunk_id == doc.doc_id
    assert chunks[0].embed_text.startswith("DBRE-104: Lock wait\n\n") and "Killed the session." in chunks[0].text


def test_long_ticket_splits_at_comment_boundaries_and_repeats_the_header():
    comments = "\n\n".join(f"**Ann, 2026-12-{day:02d}:** " + "step " * 60 for day in range(1, 6))
    doc = make_doc("Queries hang.\n\n## Comments\n\n" + comments, "jira_issue", "DBRE-104: Lock wait")
    chunks = chunk_document(doc, ChunkConfig(ticket_tokens=200)).chunks
    assert len(chunks) > 1
    assert [c.chunk_id for c in chunks] == [f"{doc.doc_id}#part{n}" for n in range(len(chunks))]
    assert all(c.embed_text.startswith("DBRE-104: Lock wait") for c in chunks)
    assert all(c.text.count("**Ann, ") == c.text.count(":** ") for c in chunks)       # no comment cut in half
    assert sum(c.text.count("**Ann, ") for c in chunks) == 5                          # every comment kept once


def test_page_sentences_are_indexed_from_zero_across_sections():
    doc = make_doc("# Diagnose\n\nCheck the queue. Then kill it.\n\n## Fix\n\n- Run `KILL 12`\n- Verify")
    result = chunk_document(doc)
    assert [s.index for s in result.sentences] == [0, 1, 2, 3]
    assert [s.text for s in result.sentences] == ["Check the queue.", "Then kill it.", "- Run `KILL 12`", "- Verify"]
    assert [s.section for s in result.sentences] == ["Diagnose", "Diagnose", "Diagnose › Fix", "Diagnose › Fix"]


def test_a_heading_starts_a_new_leaf_but_small_sections_share_a_parent():
    doc = make_doc("# A\n\nOne short sentence.\n\n# B\n\nAnother short sentence.")
    chunks = chunk_document(doc).chunks
    leaves = [c for c in chunks if c.level == "leaf"]
    assert [c.section for c in leaves] == ["A", "B"]
    assert len({c.parent_id for c in leaves}) == 1                       # both fit in one 512-token parent
    parent = next(c for c in chunks if c.level == "parent")
    assert (parent.sentence_start, parent.sentence_end) == (0, 1)


def test_leaves_respect_the_token_limit_and_point_at_a_parent_that_covers_them():
    body = "# Steps\n\n" + " ".join(f"Sentence number {n} explains one more step in detail." for n in range(40))
    result = chunk_document(make_doc(body), ChunkConfig(chunk_tokens=40, parent_tokens=120))
    leaves = [c for c in result.chunks if c.level == "leaf"]
    parents = {c.chunk_id: c for c in result.chunks if c.level == "parent"}
    assert len(leaves) > 1 and len(parents) > 1
    assert all(count_tokens(c.text) <= 40 for c in leaves)
    for leaf in leaves:
        parent = parents[leaf.parent_id]
        assert parent.sentence_start <= leaf.sentence_start and leaf.sentence_end <= parent.sentence_end
    assert sum(leaf.sentence_end - leaf.sentence_start + 1 for leaf in leaves) == len(result.sentences)


def test_code_blocks_and_tables_are_never_split():
    code = "```sql\nSELECT 1;\n\nSELECT 2;\n```"
    table = "| a | b |\n|---|---|\n| 1 | 2 |"
    result = chunk_document(make_doc(f"# Run\n\nBefore. After.\n\n{code}\n\n{table}"), ChunkConfig(chunk_tokens=5))
    texts = [s.text for s in result.sentences]
    assert code in texts and table in texts
    assert any(c.text == code for c in result.chunks if c.level == "leaf")


def test_abbreviations_do_not_end_a_sentence():
    assert split_sentences("Use a tool, e.g. Percona Toolkit. Then stop.") == [
        "Use a tool, e.g. Percona Toolkit.", "Then stop."]
    assert split_sentences("MySQL 5.7 is old. Upgrade.") == ["MySQL 5.7 is old.", "Upgrade."]


def test_embed_text_carries_title_and_section_but_text_does_not():
    doc = make_doc("# Diagnose\n\n## Locks\n\nCheck the queue.")
    leaf = next(c for c in chunk_document(doc).chunks if c.level == "leaf")
    assert leaf.embed_text == "Lock waits runbook › Diagnose › Locks\n\nCheck the queue."
    assert leaf.text == "Check the queue."
