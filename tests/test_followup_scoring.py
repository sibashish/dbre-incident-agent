"""The trajectory scoring is plain code; these tests need no LLM."""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from evals.followup_trajectory import Trajectory, compute_followup_metrics, extract_trajectory, score_case


def _call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "x"}])


def test_extract_trajectory_reads_only_the_latest_question():
    messages = [HumanMessage("q0"), _call("search_runbooks", query="old"), ToolMessage("r", tool_call_id="x"), AIMessage("a0"),
                HumanMessage("q1"), _call("get_ticket", record_id="DBRE-1"), ToolMessage("r", tool_call_id="x"), AIMessage("a1")]
    trajectory = extract_trajectory(messages)
    assert trajectory.calls == [{"name": "get_ticket", "args": {"record_id": "DBRE-1"}}]
    assert trajectory.rounds == 1 and trajectory.answer == "a1"


def test_required_tool_and_args_are_checked_case_insensitively():
    case = {"required_tools": ["get_ticket"], "tool_args": {"get_ticket": {"record_id": "DBRE-118"}}, "answer_contains": [["dbre-118"]]}
    good = Trajectory([{"name": "get_ticket", "args": {"record_id": "dbre-118"}}], 1, "DBRE-118 agrees.")
    wrong_arg = Trajectory([{"name": "get_ticket", "args": {"record_id": "DBRE-1"}}], 1, "DBRE-118 agrees.")
    assert score_case(case, good, 4, 6)["passed"]
    assert score_case(case, wrong_arg, 4, 6)["args"] is False


def test_no_tools_allowed_fails_on_any_call():
    case = {"forbidden_tools": ["*"]}
    assert score_case(case, Trajectory([], 0, "answer"), 4, 6)["tools"]
    assert not score_case(case, Trajectory([{"name": "new_search", "args": {}}], 1, "answer"), 4, 6)["tools"]


def test_search_results_must_be_hedged():
    case = {"required_tools": ["search_runbooks"]}
    calls = [{"name": "search_runbooks", "args": {"query": "q"}}]
    assert score_case(case, Trajectory(calls, 1, "DBRE-297 (unvetted) matches."), 4, 6)["hedge"]
    assert score_case(case, Trajectory(calls, 1, "DBRE-297 matches."), 4, 6)["hedge"] is False
    assert score_case({}, Trajectory([], 0, "x"), 4, 6)["hedge"] is None   # no search, nothing to hedge


def test_round_cap_and_empty_answer():
    assert score_case({}, Trajectory([], 5, "answer"), 4, 6)["cap"] is False
    assert score_case({}, Trajectory([], 1, "  "), 4, 6)["cap"] is False
    many = [{"name": "search_runbooks", "args": {}}] * 7
    assert score_case({}, Trajectory(many, 1, "answer"), 4, 6)["cap"] is False   # one round can still hold too many calls


def test_metrics_skip_checks_that_do_not_apply():
    rows = [{"checks": {"tools": True, "args": None, "answer": None, "hedge": None, "cap": True, "passed": True}},
            {"checks": {"tools": False, "args": None, "answer": None, "hedge": None, "cap": True, "passed": False}}]
    metrics = compute_followup_metrics(rows)
    assert metrics["tool_selection_rate"] == 0.5 and metrics["tool_args_rate"] == 1.0 and metrics["case_pass_rate"] == 0.5
