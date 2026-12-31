"""Document check (design 8a, step 5): does the page apply to the engineer's engine and version?

Python first: the page's status, its age and the `applies_to` hook (dbre.applicability). One LLM call then reads the page against
the version and returns the steps that hold, the steps that do not and the notes. The page is untrusted text and is never edited.
"""
from datetime import date

from checks import DESTRUCTIVE_TYPES, DocumentCheck, DocumentNote, rank_notes
from dbre.applicability import Situation, applies_to_situation
from helper.llm import call_llm
from ticket_check import is_quoted
from vectordb_rag_troubleshooting import UNTRUSTED_NOTE, to_untrusted_block

DOCUMENT_CHECK_SYSTEM_INSTRUCTION = (
    "You check whether a stored runbook or standard applies to an engineer's database engine and version. You judge only "
    "from the page text you are given and, where marked, from what you know about the engine. " + UNTRUSTED_NOTE
)

BAD_STATUSES = {"deprecated", "archived", "obsolete", "draft", "superseded"}

VERDICT_RULES = (
    "Verdict:\n"
    "- valid: the page's steps work on the engineer's engine and version.\n"
    "- outdated_for_version: one or more steps do not work on that version (a command was renamed or removed, a setting "
    "changed, a feature is not there yet).\n"
    "- unknown: the version is unknown, or the page does not let you tell."
)

NOTE_RULES = (
    "Notes for the engineer: only things to verify before running a step. Allowed types: version_mismatch, deprecated_command, "
    "internal_contradiction, missing_prerequisite_or_rollback, destructive_step_without_backup, stale_page, conflicts_with_ticket. "
    "Each note's `quote` must be copied exactly from the page. At most 5; none when the page is clean. basis is "
    "stated_in_document when the page itself shows the problem, model_knowledge when it rests on what you know about the engine "
    "(shown as 'verify against the official documentation'). Never edit or rewrite the page."
)


def page_text(record: dict) -> str:
    meta = record["metadata"]
    sections = [record["content"]]
    for key, label in (("pre_implementation", "Pre-implementation"), ("post_implementation", "Post-implementation"),
                       ("escalation", "Escalation")):
        if meta.get(key):
            sections.append(f"{label}: {meta[key]}")
    return "\n".join([record["title"], *sections])


def build_document_check_prompt(symptom: str, engine: str | None, version: str | None, record: dict) -> str:
    meta = record["metadata"]
    fields = "\n".join(f"{key}: {meta[key]}" for key in ("status", "owner", "last_updated") if meta.get(key))
    return (
        f"The engineer's incident: {symptom}\n"
        f"Engine: {engine or 'unknown'}. Version: {version or 'unknown'}.\n\n"
        f"Page {meta.get('standard_id', 'N/A')}, exactly as stored:\n{to_untrusted_block(fields + chr(10) + page_text(record))}\n\n"
        f"{VERDICT_RULES}\n\n"
        "steps_that_hold: the page's steps that work on this version, each copied exactly. flagged_steps: each step that does "
        "not work, `original` copied exactly, `corrected` the form that works on this version when you know it (shown beside "
        "the original; the page is never changed), `reason` one sentence (for example SHOW SLAVE STATUS became SHOW REPLICA "
        "STATUS in MySQL 8.0.22).\n\n"
        f"{NOTE_RULES}"
    )


def code_notes(record: dict, stale_after_days: int, today: date | None = None) -> list[DocumentNote]:
    """Notes found without the LLM: a page whose status says it should not be used, and a page not edited for a long time."""
    meta = record["metadata"]
    notes = []
    status = str(meta.get("status", "")).strip()
    if status.lower() in BAD_STATUSES:
        notes.append(DocumentNote(type="stale_page", quote=f"status: {status}", severity="high", basis="stated_in_document",
                                  problem=f"The page's status is {status}."))
    raw = meta.get("last_updated")
    if raw:
        try:
            age = ((today or date.today()) - date.fromisoformat(raw)).days
        except ValueError:
            age = 0
        if age > stale_after_days:   # age is a hint, never a verdict (decided 2026-12-29)
            notes.append(DocumentNote(type="stale_page", quote=f"last_updated: {raw}", severity="low", basis="stated_in_document",
                                      problem=f"Not edited for {age // 365} years; confirm it still matches your system."))
    return notes


def check_document(record: dict, symptom: str, engine: str | None, version: str | None, llm_provider: str,
                   stale_after_days: int = 730, llm=call_llm, today: date | None = None) -> DocumentCheck:
    """If `applies_to` rules the version out, code decides and no LLM call is made. Otherwise one call, then code drops
    quotes that are not in the page and adds the status and age notes."""
    meta = record["metadata"]
    notes_from_code = code_notes(record, stale_after_days, today)
    if applies_to_situation(meta, Situation(engine, version)) == "no":
        applies_to = meta.get("applies_to") or {}
        reason = f"The page applies to {engine or 'another engine'} {applies_to.get('min', '')}-{applies_to.get('max', '')}; you are on {version or 'another engine'}."
        note = DocumentNote(type="version_mismatch", quote=f"applies_to: {applies_to}", severity="high",
                            basis="stated_in_document", problem=reason)
        return DocumentCheck(verdict="outdated_for_version", steps_that_hold=[], flagged_steps=[],
                             notes=rank_notes([note, *notes_from_code]))
    result = llm(
        prompt=build_document_check_prompt(symptom, engine, version, record),
        system_instruction=DOCUMENT_CHECK_SYSTEM_INSTRUCTION, temperature=0.0,
        response_schema=DocumentCheck, provider=llm_provider,
    )
    if not isinstance(result, DocumentCheck):
        raise TypeError(f"document check returned {type(result).__name__}, not DocumentCheck")
    text = page_text(record)
    holds = [step for step in result.steps_that_hold if is_quoted(step, text)]
    flagged = [step for step in result.flagged_steps if is_quoted(step.original, text)]
    own = {n.type for n in notes_from_code}
    notes = [n for n in result.notes if is_quoted(n.quote, text) and n.type not in own] + notes_from_code   # code's stale_page wins
    verdict = result.verdict
    if verdict == "outdated_for_version" and not flagged and not any(n.type == "version_mismatch" for n in notes):
        verdict = "unknown"   # outdated needs at least one quoted step or note that shows it
    return DocumentCheck(verdict=verdict, steps_that_hold=holds, flagged_steps=flagged, notes=rank_notes(notes))


def compose_document_check(page_id: str, check: DocumentCheck, live: str = "") -> str:
    lines = [f"\nDocument check for {page_id}: {check.verdict.replace('_', ' ')} (the page is shown as stored; it was not edited)"]
    if live:
        lines.append(f"  {live}")
    for step in check.flagged_steps:
        corrected = f" -> on your version: {step.corrected}" if step.corrected else ""
        lines.append(f"  FLAGGED: {step.original}{corrected} ({step.reason})")
    if check.steps_that_hold:
        lines.append("  Steps that hold for your version:")
        lines.extend(f"    - {step}" for step in check.steps_that_hold)
    if check.notes:
        lines.append("  Notes for the engineer:")
        for note in check.notes:
            origin = "" if note.basis == "stated_in_document" else " (from model knowledge, verify against the official documentation)"
            top = "!! " if note.type in DESTRUCTIVE_TYPES else ""
            suggestion = f" Suggested: {note.suggestion}" if note.suggestion else ""
            lines.append(f"    - {top}[{note.severity}] {note.type}: {note.problem}{origin} Quote: \"{note.quote}\".{suggestion}")
        lines.append("  Please verify these items before running anything from the page.")
    return "\n".join(lines)
