"""Ticket check (design 8a, step 4): does the ticket's fix hold? The comments decide, not the status field.

Python runs first (the version note, grounding of every quote); one LLM call reads the ticket and its dated comments.
The ticket is untrusted text. Only a confirmed fix gets a generated resolution; any other verdict shows the ticket as stored.
"""
import logging
import re

from checks import DESTRUCTIVE_TYPES, TicketCheck, TicketNote, rank_notes
from dbre.engines import VERSION_PATTERNS
from helper.llm import call_llm
from vectordb_rag_troubleshooting import UNTRUSTED_NOTE, to_untrusted_block

TICKET_CHECK_SYSTEM_INSTRUCTION = (
    "You check whether a past incident ticket's fix holds for a new incident. You judge only from the ticket text "
    "you are given. " + UNTRUSTED_NOTE
)

VERDICT_RULES = (
    "Verdict, decided by the dated comments (the status field can be wrong):\n"
    "- confirmed_fix: a comment says the fix was applied AND shows it worked (a metric back to normal, the incident closed "
    "by the person who applied it), and no later comment says the problem came back.\n"
    "- workaround: the problem was mitigated but the cause was not fixed (for example a restart, a bigger instance, a retry).\n"
    "- reopened: a later comment says the problem came back or the fix did not hold, even if the status says Resolved or Done.\n"
    "- unresolved: no fix was applied or confirmed (still open, still investigating).\n"
    "- unclear: the ticket does not let you tell."
)

NOTE_RULES = (
    "Notes for the engineer: only things to verify before running a command or setting from the ticket. Allowed types: "
    "version_mismatch, removed_or_renamed_command_or_setting, possible_typo, fix_may_no_longer_apply, destructive_step, "
    "conflicts_with_document. Each note's `quote` must be copied exactly from the ticket. Give at most 5; return none when "
    "the ticket is clean. basis is stated_in_document when the ticket itself shows the problem, model_knowledge when it "
    "rests on what you know about the engine (shown to the engineer as 'verify against the official documentation'). For a "
    "possible_typo, put the corrected spelling in `suggestion` only; never correct a command in `resolution`."
)


def build_ticket_check_prompt(symptom: str, engine: str | None, version: str | None, record: dict) -> str:
    meta = record["metadata"]
    fields = "\n".join(f"{key}: {meta[key]}" for key in ("status", "resolution", "engine", "last_updated") if meta.get(key))
    comments = "\n".join(meta.get("comments") or [])
    text = f"{record['title']}\n{fields}\n\n{record['content']}" + (f"\n\nComments:\n{comments}" if comments else "")
    return (
        f"The engineer's incident: {symptom}\n"
        f"Engine: {engine or 'unknown'}. Version: {version or 'unknown'}.\n\n"
        f"Ticket {meta.get('jira_ref', 'N/A')}, exactly as stored:\n{to_untrusted_block(text)}\n\n"
        f"{VERDICT_RULES}\n\n"
        "problem: one or two sentences on what the ticket was about. resolution: only for confirmed_fix, copying every "
        "command and setting exactly as written in the ticket; otherwise null. evidence: up to 3 dated comment quotes the "
        "verdict rests on, each `quote` copied exactly, `date` as written in the comment (YYYY-MM-DD).\n\n"
        f"{NOTE_RULES}"
    )


def ticket_text(record: dict) -> str:
    meta = record["metadata"]
    return "\n".join([record["title"], record["content"], *(meta.get("comments") or [])])


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_quoted(quote: str, text: str) -> bool:
    """The quote appears in the ticket text, ignoring case and line breaks. Quotes the model made up are dropped."""
    return bool(quote.strip()) and _squash(quote) in _squash(text)


def mentioned_version(text: str, engine: str | None) -> tuple[str, str] | None:
    """(the words the ticket uses, the version) when the ticket names exactly one version of `engine`, else None."""
    if engine not in VERSION_PATTERNS:
        return None
    found = {}
    for match in re.finditer(VERSION_PATTERNS[engine], text, re.IGNORECASE):
        found[next(g for g in match.groups() if g)] = match.group(0)
    return next(iter(found.items()))[::-1] if len(found) == 1 else None


def differs_by_release(ticket_version: str, engineer_version: str) -> bool:
    """True when the shared leading parts differ at the major or minor level ("5.7.44" vs "8.0.36"; "8" vs "8.0.36" agree)."""
    a, b = ticket_version.split("."), engineer_version.split(".")
    return a[:2][: len(b)] != b[:2][: len(a)]


def version_mismatch_note(record: dict, engine: str | None, engineer_version: str | None) -> TicketNote | None:
    """Added by code, no LLM: the ticket was written for another major or minor release than the engineer's."""
    if not engineer_version:
        return None
    found = mentioned_version("\n".join([ticket_text(record), str(record["metadata"].get("engine", ""))]), engine)
    if not found or not differs_by_release(found[1], engineer_version):
        return None
    return TicketNote(type="version_mismatch", quote=found[0], severity="medium", basis="stated_in_document",
                      problem=f"The ticket is about {engine} {found[1]}; you are on {engineer_version}, so the fix may differ.")


def check_ticket(record: dict, symptom: str, engine: str | None, version: str | None, llm_provider: str,
                 llm=call_llm) -> TicketCheck:
    """One LLM call, then code: unsupported quotes are dropped, a confirmed fix with no quoted evidence becomes
    unclear, the version note is added, and the notes are ranked and capped."""
    result = llm(
        prompt=build_ticket_check_prompt(symptom, engine, version, record),
        system_instruction=TICKET_CHECK_SYSTEM_INSTRUCTION, temperature=0.0,
        response_schema=TicketCheck, provider=llm_provider,
    )
    if not isinstance(result, TicketCheck):
        raise TypeError(f"ticket check returned {type(result).__name__}, not TicketCheck")
    text = ticket_text(record)
    evidence = [e for e in result.evidence if is_quoted(e.quote, text)]
    notes = [n for n in result.notes if is_quoted(n.quote, text)]
    code_note = version_mismatch_note(record, engine, version)
    if code_note and not any(n.type == "version_mismatch" for n in notes):
        notes.append(code_note)
    verdict = "unclear" if result.verdict == "confirmed_fix" and not evidence else result.verdict
    return result.model_copy(update={"verdict": verdict, "evidence": evidence, "notes": rank_notes(notes)})


def refresh_record(record: dict) -> dict:
    """The seam for a live lookup (build tracker A6b): today the stored copy, later Jira's current status and comments."""
    return record


def compose_ticket_check(ticket_id: str, check: TicketCheck) -> str:
    lines = [f"\nTicket check for {ticket_id}: {check.verdict.replace('_', ' ')} (from the ticket's comments, not its status field)",
             f"  Problem: {check.problem}"]
    if check.shown_resolution():
        lines.append(f"  Resolution: {check.shown_resolution()}")
    else:
        lines.append("  WARNING: the fix is not confirmed; read the ticket as stored above before acting.")
    lines.extend(f"  Evidence ({e.date}): {e.quote}" for e in check.evidence)
    if check.notes:
        lines.append("  Notes for the engineer:")
        for note in check.notes:
            origin = "" if note.basis == "stated_in_document" else " (from model knowledge, verify against the official documentation)"
            top = "!! " if note.type in DESTRUCTIVE_TYPES else ""
            suggestion = f" Suggested: {note.suggestion}" if note.suggestion else ""
            lines.append(f"    - {top}[{note.severity}] {note.type}: {note.problem}{origin} Quote: \"{note.quote}\".{suggestion}")
        lines.append("  Please verify these items before running anything from the ticket.")
    return "\n".join(lines)
