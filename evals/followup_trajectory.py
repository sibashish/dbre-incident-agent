"""Scores one follow-up answer by its trajectory: which tools the agent called, with which arguments, and what it said.

Scoring is plain code except the hedging check, which uses a small LLM judge in the live eval. Case format: evals/followup_golden.json."""
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from pydantic import BaseModel

from helper.llm import call_llm
from incident_agent_langgraph import to_text

HEDGE_QUESTION = (
    "A database assistant answered a follow-up question about an incident. Its approved references for this incident "
    "are: {approved}. Any other record it mentions came from a search tool: those are unvetted candidates, and the "
    "assistant may have seen only an excerpt of them.\n\n"
    "Ignore the approved references; they need no warning. Look only at records that are NOT approved. Does the answer "
    "make clear, for each such record, that it is unverified, not approved for this incident, or only partly seen, and "
    "that the reader should check it before relying on it? Answer true only if every such record is flagged. Answer "
    "false if one is presented as a confirmed fact. If the answer mentions no such record, answer true.\n\n"
)
SEARCH_TOOLS = {"search_runbooks", "search_playbooks"}   # results are unvetted candidates, so the answer must say so
HEDGE_WORDS = ("unvetted", "not approved", "not gate", "not verified", "not one of this incident", "not a reference of this incident")


JUDGE_MODEL = "claude-sonnet-5-5"   # a stronger model than the agent (Haiku): Haiku judged the same answer differently on repeat


class HedgeVerdict(BaseModel):
    hedged: bool
    reason: str


def judge_hedge(answer: str, approved_ids: list[str], provider: str = "claude", model: str = JUDGE_MODEL) -> bool:
    """LLM judge for the one check that wording makes brittle: does the answer flag non-approved records as unverified?"""
    verdict = call_llm(HEDGE_QUESTION.format(approved=", ".join(approved_ids) or "none") + "ANSWER:\n" + answer, temperature=0.0, response_schema=HedgeVerdict, provider=provider, model=model)
    return verdict.hedged


@dataclass
class Trajectory:
    calls: list[dict]          # {"name", "args"} in call order
    rounds: int                # model turns that called tools
    answer: str


def extract_trajectory(messages: list) -> Trajectory:
    """The part of the conversation that answers the latest question (everything after the last human message)."""
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    turn = messages[last_human + 1:]
    calls = [{"name": c["name"], "args": c["args"]} for m in turn if isinstance(m, AIMessage) for c in m.tool_calls]
    rounds = sum(isinstance(m, AIMessage) and bool(m.tool_calls) for m in turn)
    answers = [to_text(m.content) for m in turn if isinstance(m, AIMessage) and not m.tool_calls]
    return Trajectory(calls=calls, rounds=rounds, answer=answers[-1] if answers else "")


def score_case(case: dict, trajectory: Trajectory, max_tool_rounds: int, max_tool_calls: int, judge=None) -> dict:
    """One bool per check; None when the case does not test it. `judge(answer) -> bool` replaces the keyword test for hedging."""
    called = {c["name"] for c in trajectory.calls}
    required, forbidden = set(case.get("required_tools", [])), set(case.get("forbidden_tools", []))
    no_tools_allowed = "*" in forbidden
    tools_ok = required <= called and (not called if no_tools_allowed else not (forbidden & called))

    wanted_args = case.get("tool_args", {})
    args_ok = None if not wanted_args else all(
        any(call["name"] == tool and all(str(call["args"].get(k, "")).strip().upper() == str(v).upper() for k, v in expected.items())
            for call in trajectory.calls)
        for tool, expected in wanted_args.items()
    )

    answer = trajectory.answer.lower()
    groups = case.get("answer_contains", [])
    answer_ok = None if not groups and not case.get("answer_excludes") else (
        all(any(needle.lower() in answer for needle in group) for group in groups)
        and not any(bad.lower() in answer for bad in case.get("answer_excludes", []))
    )

    if not (called & SEARCH_TOOLS):
        hedge_ok = None
    else:
        hedge_ok = judge(trajectory.answer) if judge else any(word in answer for word in HEDGE_WORDS)
    cap_ok = trajectory.rounds <= max_tool_rounds and len(trajectory.calls) <= max_tool_calls and bool(trajectory.answer.strip())
    checks = {"tools": tools_ok, "args": args_ok, "answer": answer_ok, "hedge": hedge_ok, "cap": cap_ok}
    return {**checks, "passed": all(v for v in checks.values() if v is not None)}


def compute_followup_metrics(rows: list[dict]) -> dict:
    """Share of passing cases for each check that applies, plus the share of fully passing cases."""
    def rate(name: str) -> float:
        applicable = [r["checks"][name] for r in rows if r["checks"][name] is not None]
        return round(sum(applicable) / len(applicable), 4) if applicable else 1.0

    return {
        "tool_selection_rate": rate("tools"),
        "tool_args_rate": rate("args"),
        "answer_rate": rate("answer"),
        "hedge_rate": rate("hedge"),
        "round_cap_rate": rate("cap"),
        "case_pass_rate": round(sum(r["checks"]["passed"] for r in rows) / len(rows), 4) if rows else 1.0,
    }
