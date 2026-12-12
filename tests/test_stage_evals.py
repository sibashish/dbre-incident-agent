"""Unit tests for the stage evals' pure scoring code (no database, no LLM)."""
from evals.stage_evals.retrieval_eval import score_ranking, summarize_retrieval


def test_score_ranking_right_ticket_first():
    assert score_ranking(["DBRE-104", "DBRE-258", "DBRE-276"], ["DBRE-104"], 3) == {
        "recall_at_k": 1, "hit_at_1": 1, "reciprocal_rank": 1.0}


def test_score_ranking_right_ticket_second():
    assert score_ranking(["DBRE-258", "DBRE-104", "DBRE-276"], ["DBRE-104"], 3) == {
        "recall_at_k": 1, "hit_at_1": 0, "reciprocal_rank": 0.5}


def test_score_ranking_needs_all_expected_for_recall():
    scores = score_ranking(["DBRE-104", "DBRE-192", "DBRE-276"], ["DBRE-104", "DBRE-258"], 3)
    assert scores["recall_at_k"] == 0 and scores["hit_at_1"] == 1


def test_score_ranking_any_acceptable_playbook_is_enough():
    scores = score_ranking(["STD-CHG-07", "STD-PERF-02"], ["STD-PERF-02", "STD-CAP-06"], 3, need_all=False)
    assert scores == {"recall_at_k": 1, "hit_at_1": 0, "reciprocal_rank": 0.5}


def test_summarize_counts_only_cases_with_answers():
    def row(case_id, group, expected, ticket_scores, forbidden=(), forbidden_at_1=0):
        return {"id": case_id, "group": group, "expected_jira": list(expected), "acceptable_standards": [],
                "ticket_scores": ticket_scores, "playbook_scores": {}, "forbidden_jira": list(forbidden),
                "forbidden_at_1": forbidden_at_1}
    rows = [
        row("a", "in_domain", ["DBRE-104"], {"recall_at_k": 1, "hit_at_1": 1, "reciprocal_rank": 1.0}, ["DBRE-192"]),
        row("b", "in_domain", ["DBRE-118"], {"recall_at_k": 1, "hit_at_1": 0, "reciprocal_rank": 0.5}, ["DBRE-205"], 1),
        row("c", "off_topic", [], {}),
        row("d", "no_runbook", [], {}, ["DBRE-104"], 1),
    ]
    rows.append({**rows[0], "id": "p", "expected_jira": [], "acceptable_standards": ["STD-PERF-02"],
                 "playbook_scores": {"recall_at_k": 1, "hit_at_1": 1, "reciprocal_rank": 1.0}, "forbidden_jira": []})
    summary = summarize_retrieval(rows)
    assert summary["tickets"] == {"recall_at_k": 1.0, "hit_at_1": 0.5, "mrr": 0.75, "cases": 2}
    assert summary["forbidden_at_1"] == 0.5 and summary["forbidden_cases"] == 2   # "d" (no_runbook) excluded