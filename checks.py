from typing import Literal

from pydantic import BaseModel

# Typed outputs of the checked answer (design 8a). The schemas carry no length limits because structured
# output rejects some constraints; the caps and the ordering are applied in code (rank_notes).

MAX_NOTES = 5

Severity = Literal["low", "medium", "high"]
# "stated_in_document" quotes the page or ticket; "model_knowledge" is shown as "verify against the official docs".
Basis = Literal["stated_in_document", "model_knowledge"]

TicketNoteType = Literal[
    "version_mismatch", "removed_or_renamed_command_or_setting", "possible_typo",
    "fix_may_no_longer_apply", "destructive_step", "conflicts_with_document",
]
DocumentNoteType = Literal[
    "version_mismatch", "deprecated_command", "internal_contradiction", "missing_prerequisite_or_rollback",
    "destructive_step_without_backup", "stale_page", "conflicts_with_ticket",
]
# Note types that are always shown at the top severity: running them wrongly loses data or availability.
DESTRUCTIVE_TYPES = {"destructive_step", "destructive_step_without_backup"}

TicketVerdict = Literal["confirmed_fix", "workaround", "reopened", "unresolved", "unclear"]
DocumentVerdict = Literal["valid", "outdated_for_version", "unknown"]


class Note(BaseModel):
    """One thing the engineer should verify before acting. `quote` is copied from the record."""
    quote: str
    problem: str
    severity: Severity
    basis: Basis
    suggestion: str | None = None  # a corrected spelling or command, shown in the note only, never applied


class TicketNote(Note):
    type: TicketNoteType


class DocumentNote(Note):
    type: DocumentNoteType


class Evidence(BaseModel):
    """A dated comment the verdict rests on. The comments decide, not the ticket's status field."""
    date: str
    quote: str


class TicketCheck(BaseModel):
    """Does the ticket's fix hold? Only `confirmed_fix` gets a generated problem and resolution summary."""
    verdict: TicketVerdict
    problem: str
    resolution: str | None = None
    evidence: list[Evidence]
    notes: list[TicketNote]

    def shown_resolution(self) -> str | None:
        """The generated resolution, only for a confirmed fix; any other verdict shows the ticket verbatim."""
        return self.resolution if self.verdict == "confirmed_fix" else None


class FlaggedStep(BaseModel):
    """A page step that does not hold for the engineer's version, beside its corrected form."""
    original: str
    corrected: str | None = None
    reason: str


class DocumentCheck(BaseModel):
    """Does the page apply to the engineer's version? The page itself is never edited."""
    verdict: DocumentVerdict
    steps_that_hold: list[str]
    flagged_steps: list[FlaggedStep]
    notes: list[DocumentNote]


def rank_notes(notes: list, limit: int = MAX_NOTES) -> list:
    """Strongest first, destructive steps at the top, at most `limit`. Empty in, empty out: no block when clean."""
    order = {"high": 0, "medium": 1, "low": 2}

    def key(note) -> tuple[int, int]:
        top = note.type in DESTRUCTIVE_TYPES
        return (0 if top else 1, 0 if top else order[note.severity])

    return sorted(notes, key=key)[:limit]  # sorted() is stable, so the model's own order breaks ties
