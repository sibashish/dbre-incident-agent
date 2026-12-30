"""Database engine and version detection: the database pack's plain-function contract (no I/O, no LLM).

Moved out of vectordb_rag_troubleshooting.py, which re-exports every name so existing imports keep working.
"""
import re

# Engine words in a query, by engine family. When a query names exactly one family, tickets written
# for a different engine are dropped before the gate (E-005); multi-engine tickets always stay.
ENGINE_PATTERNS = {
    "mysql": r"\bmysql\b|\binnodb\b|\bmariadb\b|\bpercona\b|\bERROR \d{4} \([0-9A-Z]{5}\)",
    "postgres": r"\bpostgres(?:ql)?\b|\bpsql\b|\bpg_\w+|\bpgbouncer\b|\bautovacuum\b",
    "mongodb": r"\bmongo(?:db)?\b",
    "redis": r"\bredis\b",
    "cassandra": r"\bcassandra\b",
    "oracle": r"\boracle\b|\bORA-\d{5}\b",
    "sqlserver": r"\bsql server\b|\bmssql\b",
}

# Version numbers by engine family, for the checked answer (design 8a): "MySQL 8.0.35", "mysql8", "PG16",
# "PostgreSQL 16.2", "version 8.0". Only the families the checks cover.
_VERSION = r"v?(\d+(?:\.\d+){0,2})\b"
VERSION_PATTERNS = {
    "mysql": rf"\b(?:mysql|mariadb|percona)[\s:_-]{{0,2}}{_VERSION}|\bversion\s+{_VERSION}",
    "postgres": rf"\b(?:postgres(?:ql)?|psql|pg)[\s:_-]{{0,2}}{_VERSION}|\bversion\s+{_VERSION}",
}
VERSION_AMBIGUOUS = "ambiguous"
VERSION_QUESTIONS = {
    "missing": "Which {engine} version is affected? Give a version such as 8.0.36, or say I don't know.",
    "ambiguous": "The symptom names more than one {engine} version. Which one has the problem? Give a version such as 8.0.36, or say I don't know.",
}


def detect_engine_family(query: str) -> str | None:
    """The one engine family the query names, or None when it names none or several."""
    found = {family for family, pattern in ENGINE_PATTERNS.items() if re.search(pattern, query, re.IGNORECASE)}
    return found.pop() if len(found) == 1 else None


def detect_engine_version(symptom: str, engine: str | None) -> str | None:
    """The one version of `engine` the symptom names ("8.0.35", "8.0", "16"), None when it names none,
    or VERSION_AMBIGUOUS when it names two (primary 8.0, replica 5.7). "8.0" and "8.0.35" count as one."""
    if engine not in VERSION_PATTERNS:
        return None
    # each pattern alternative has its own group, so take whichever one matched
    found = {next(g for g in m.groups() if g) for m in re.finditer(VERSION_PATTERNS[engine], symptom, re.IGNORECASE)}
    # keep only the most specific form of each version: "8.0" is dropped when "8.0.35" is also named
    found = {v for v in found if not any(o != v and o.startswith(v + ".") for o in found)}
    if len(found) > 1:
        return VERSION_AMBIGUOUS
    return found.pop() if found else None


def parse_version_answer(answer: str | None) -> str | None:
    """The version in the engineer's reply to the version question; None for "I don't know" or anything without a number."""
    match = re.search(r"\d+(?:\.\d+){0,2}", answer or "")
    return match.group(0) if match else None


def detect_ticket_engines(engine: str | None) -> set[str]:
    """Families a ticket's `engine` metadata covers. Empty means multi-engine (applies to any query)."""
    return {family for family, pattern in ENGINE_PATTERNS.items() if re.search(pattern, engine or "", re.IGNORECASE)}


def detect_record_engines(metadata: dict) -> set[str]:
    """Families a record applies to: a playbook's `engines` list, else a ticket's `engine` text. Empty means any."""
    if "engines" in metadata:
        return set(metadata["engines"])
    return detect_ticket_engines(metadata.get("engine"))


def filter_by_engine(hits: list[dict], family: str | None) -> list[dict]:
    if family is None:
        return hits
    kept = []
    for hit in hits:
        families = detect_record_engines(hit["metadata"])
        if not families or family in families:
            kept.append(hit)
    return kept
