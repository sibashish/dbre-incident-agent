"""Chunking, source-independent: a SourceDocument in, searchable chunks and the sentence index out.

Tickets stay one chunk (split at comment boundaries only when long). Pages become heading-aware leaves (a heading starts a new leaf) inside
parents that may span headings, and every sentence keeps (doc_id, index), so sentence window and auto-merge are query-time choices
that need no re-ingest. Code blocks and tables are never split.
"""
import math
import re
from dataclasses import dataclass
from typing import Literal

from sources.base import SourceDocument

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\[(*])")
ABBREVIATIONS = ("e.g.", "i.e.", "vs.", "approx.", "fig.", "no.")
LIST_ITEM = re.compile(r"^\s*(?:[-*]|\d+\.)\s")
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
COMMENT_START = re.compile(r"\n\n(?=\*\*[^*\n]+, \d{4}-\d{2}-\d{2}:\*\*)")
COMMENTS_HEADING = "\n\n## Comments\n\n"


@dataclass(frozen=True)
class ChunkConfig:
    chunk_tokens: int = 128      # leaf size (the searched unit of a page)
    parent_tokens: int = 512     # auto-merge parent size
    ticket_tokens: int = 1000    # a ticket longer than this is split at comment boundaries


@dataclass(frozen=True)
class Sentence:
    doc_id: str
    index: int       # position in the document, so a window is "index - n .. index + n"
    text: str
    section: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    level: Literal["ticket", "leaf", "parent"]
    text: str                     # what is sent to the LLM
    embed_text: str               # header + text: what is embedded and keyword-indexed
    section: str
    parent_id: str | None         # leaves point at their parent
    sentence_start: int | None    # inclusive range into the document's sentences; None for tickets
    sentence_end: int | None


@dataclass
class ChunkedDocument:
    doc_id: str
    chunks: list[Chunk]
    sentences: list[Sentence]


def count_tokens(text: str) -> int:
    """About four characters per token; close enough to size chunks without a model-specific tokenizer."""
    return math.ceil(len(text) / 4)


def header(doc: SourceDocument, section: str = "") -> str:
    return doc.title if not section or section == doc.title else f"{doc.title} › {section}"


def chunk_document(doc: SourceDocument, cfg: ChunkConfig = ChunkConfig()) -> ChunkedDocument:
    if doc.content_type == "jira_issue":
        return ChunkedDocument(doc.doc_id, chunk_ticket(doc, cfg), [])
    return chunk_page(doc, cfg)


def chunk_ticket(doc: SourceDocument, cfg: ChunkConfig) -> list[Chunk]:
    """One chunk per ticket. When too long: fields and comments stay whole, the header repeats on each part."""
    head = header(doc)
    if count_tokens(head + "\n\n" + doc.body_text) <= cfg.ticket_tokens:
        return [_ticket_chunk(doc, 0, head, doc.body_text, single=True)]
    body, _, comments = doc.body_text.partition(COMMENTS_HEADING)
    segments = [body] + (COMMENT_START.split(comments) if comments else [])
    parts: list[list[str]] = [[]]
    for segment in segments:
        used = count_tokens("\n\n".join([head] + parts[-1] + [segment]))
        if parts[-1] and used > cfg.ticket_tokens:
            parts.append([])
        parts[-1].append(segment)
    return [_ticket_chunk(doc, n, head, "\n\n".join(part)) for n, part in enumerate(parts)]


def _ticket_chunk(doc: SourceDocument, part: int, head: str, body: str, single: bool = False) -> Chunk:
    chunk_id = doc.doc_id if single else f"{doc.doc_id}#part{part}"
    return Chunk(chunk_id, doc.doc_id, "ticket", body, f"{head}\n\n{body}", "", None, None, None)


def chunk_page(doc: SourceDocument, cfg: ChunkConfig) -> ChunkedDocument:
    sentences: list[Sentence] = []
    sections: list[tuple[str, list[int]]] = []
    for section, unit in iter_units(doc.body_text):
        if not sections or sections[-1][0] != section:
            sections.append((section, []))
        sentences.append(Sentence(doc.doc_id, len(sentences), unit, section))
        sections[-1][1].append(len(sentences) - 1)
    leaves = [(section, leaf) for section, indexes in sections for leaf in pack(indexes, sentences, cfg.chunk_tokens)]
    chunks: list[Chunk] = []
    leaf_count = 0
    for parent_count, group in enumerate(pack_groups([leaf for _, leaf in leaves], sentences, cfg.parent_tokens)):
        parent_id = f"{doc.doc_id}#P{parent_count}"
        members = []
        for leaf in group:
            section = leaves[leaf_count][0]
            text = join_sentences(leaf, sentences)
            members.append(Chunk(f"{doc.doc_id}#L{leaf_count}", doc.doc_id, "leaf", text,
                                 f"{header(doc, section)}\n\n{text}", section, parent_id, leaf[0], leaf[-1]))
            leaf_count += 1
        span = [i for leaf in group for i in leaf]
        text = join_sentences(span, sentences)
        section = members[0].section
        chunks.append(Chunk(parent_id, doc.doc_id, "parent", text, f"{header(doc, section)}\n\n{text}", section, None,
                            span[0], span[-1]))
        chunks.extend(members)
    return ChunkedDocument(doc.doc_id, chunks, sentences)


def join_sentences(indexes: list[int], sentences: list[Sentence]) -> str:
    return "\n".join(sentences[i].text for i in indexes)


def pack(indexes: list[int], sentences: list[Sentence], limit: int) -> list[list[int]]:
    """Consecutive sentences into groups of at most `limit` tokens; an oversized sentence (code, table) stands alone."""
    groups: list[list[int]] = []
    used = 0
    for i in indexes:
        size = count_tokens(sentences[i].text)
        if not groups or used + size > limit:
            groups.append([])
            used = 0
        groups[-1].append(i)
        used += size
    return groups


def pack_groups(leaves: list[list[int]], sentences: list[Sentence], limit: int) -> list[list[list[int]]]:
    """Consecutive leaves of the document (across headings) into parents of at most `limit` tokens."""
    parents: list[list[list[int]]] = []
    used = 0
    for leaf in leaves:
        size = count_tokens(join_sentences(leaf, sentences))
        if not parents or used + size > limit:
            parents.append([])
            used = 0
        parents[-1].append(leaf)
        used += size
    return parents


def iter_units(markdown: str):
    """Yield (section path, unit): one unit per sentence, list item, code block or table."""
    stack: dict[int, str] = {}
    for kind, text in parse_blocks(markdown):
        if kind == "heading":
            level, title = len(text.split(" ")[0]), HEADING.match(text).group(2).strip()
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = title
            continue
        section = " › ".join(stack[k] for k in sorted(stack))
        for unit in ([text] if kind in ("code", "table") else split_sentences(text)):
            yield section, unit


def parse_blocks(markdown: str) -> list[tuple[str, str]]:
    """Markdown to (kind, text) blocks: heading, code (fenced), table, item (list line) or text (paragraph)."""
    blocks: list[tuple[str, str]] = []
    paragraph: list[str] = []
    table: list[str] = []
    lines = markdown.split("\n")

    def flush():
        if paragraph:
            blocks.append(("text", " ".join(paragraph)))
            paragraph.clear()
        if table:
            blocks.append(("table", "\n".join(table)))
            table.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith("```"):
            flush()
            fence = [line]
            i += 1
            while i < len(lines) and not lines[i].lstrip().startswith("```"):
                fence.append(lines[i])
                i += 1
            fence.append(lines[i] if i < len(lines) else "```")
            blocks.append(("code", "\n".join(fence)))
        elif HEADING.match(line):
            flush()
            blocks.append(("heading", line))
        elif line.lstrip().startswith("|"):
            if paragraph:
                flush()
            table.append(line)
        elif not line.strip():
            flush()
        elif LIST_ITEM.match(line):
            flush()
            blocks.append(("item", line.strip()))
        else:
            if table:
                flush()
            paragraph.append(line.strip())
        i += 1
    flush()
    return blocks


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends, then glue back pieces that only ended on an abbreviation such as "e.g."."""
    merged: list[str] = []
    for piece in SENTENCE_END.split(text.strip()):
        if merged and merged[-1].lower().endswith(ABBREVIATIONS):
            merged[-1] += " " + piece
        else:
            merged.append(piece)
    return [piece for piece in merged if piece]
