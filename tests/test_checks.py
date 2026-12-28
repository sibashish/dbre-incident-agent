from checks import DocumentCheck, DocumentNote, TicketCheck, TicketNote, rank_notes


def doc_note(type_: str, severity: str, problem: str = "p") -> DocumentNote:
    return DocumentNote(type=type_, quote="q", problem=problem, severity=severity, basis="stated_in_document")


def test_rank_notes_puts_destructive_first_then_by_severity():
    notes = [
        doc_note("stale_page", "low", "a"),
        doc_note("deprecated_command", "high", "b"),
        doc_note("destructive_step_without_backup", "medium", "c"),  # forced to the top whatever its severity
        doc_note("internal_contradiction", "medium", "d"),
    ]
    assert [n.problem for n in rank_notes(notes)] == ["c", "b", "d", "a"]


def test_rank_notes_caps_at_five_and_keeps_model_order_for_ties():
    notes = [doc_note("stale_page", "medium", str(i)) for i in range(8)]
    assert [n.problem for n in rank_notes(notes)] == ["0", "1", "2", "3", "4"]


def test_rank_notes_empty_stays_empty():
    assert rank_notes([]) == []


def test_resolution_is_shown_only_for_a_confirmed_fix():
    fields = dict(problem="replica lag", resolution="raise slave_parallel_workers", evidence=[], notes=[])
    assert TicketCheck(verdict="confirmed_fix", **fields).shown_resolution() == "raise slave_parallel_workers"
    for verdict in ("workaround", "reopened", "unresolved", "unclear"):
        assert TicketCheck(verdict=verdict, **fields).shown_resolution() is None


def test_typo_note_carries_the_suggestion_without_changing_the_quote():
    note = TicketNote(type="possible_typo", quote="innodb_buffer_pool_sze=8G", problem="unknown setting",
                      severity="medium", basis="model_knowledge", suggestion="innodb_buffer_pool_size")
    assert note.quote == "innodb_buffer_pool_sze=8G"
    assert note.suggestion == "innodb_buffer_pool_size"


def test_schemas_build_for_structured_output():
    # both providers turn these into a JSON schema; a limit or a type they reject would break it here first
    for model in (TicketCheck, DocumentCheck):
        schema = model.model_json_schema()
        assert "maxItems" not in str(schema)
        assert "verdict" in schema["properties"]
