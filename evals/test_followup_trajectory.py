"""
Trajectory evals of the ReAct follow-up agent (E-017 step C): for each golden question on an open incident, did the
agent call the right read-only tools with the right arguments, stay under the tool-round cap, and answer without
presenting unvetted search results as approved? Scoring is plain code (evals/followup_trajectory.py) plus an LLM judge for the hedging check.

Needs ANTHROPIC_API_KEY (the agent is a Claude tool-calling model); about 10 questions, roughly 40 Claude calls.
    RUN_EVALS=1 pytest evals/test_followup_trajectory.py -s
"""
import functools
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from config import load_config
from evals.followup_trajectory import compute_followup_metrics, extract_trajectory, judge_hedge, score_case
from incident_agent_langgraph import build_incident_graph, run_followup, run_incident
from langgraph.checkpoint.memory import MemorySaver
from helper.ingestion_store import ingest_fingerprint
from helper.vector_database_helper_gemini import build_pg_connection
from tenancy import current_tenant
from vectordb_rag_troubleshooting import to_pg_table_name

EVAL_DIR = Path(__file__).parent
GOLDEN_FILE = EVAL_DIR / "followup_golden.json"
RESULTS_DIR = EVAL_DIR / "results"
DB_TARGET = os.getenv("EVAL_DB_TARGET", "docker")
CFG = load_config(overrides=[f"store.target={DB_TARGET}", "llm.provider=claude", "conversation.followup_mode=react",
                                  "checks.ask_version=false", "checks.ticket_check=false", "checks.document_check=false"])   # the eval measures the follow-up agent, not the checks
INCIDENT_SYMPTOM = "Aurora MySQL reader replica lag spiked during the month-end reports"
THRESHOLDS = {"tool_selection_rate": 0.8, "tool_args_rate": 0.8, "answer_rate": 0.8, "hedge_rate": 0.8, "round_cap_rate": 1.0}

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_EVALS") != "1" or not os.getenv("ANTHROPIC_API_KEY"),
    reason="Needs RUN_EVALS=1 and ANTHROPIC_API_KEY (the follow-up agent is a Claude tool-calling model).",
)


def golden_cases(table: str) -> list[dict]:
    """The golden file names tickets by their seed keys (DBRE-118); Jira gave the ingested tickets keys of its own and kept the
    seed key as the label seed-<KEY>. Every seed key that has a ticket is swapped for the Jira key, in one pass; a key with no
    ticket (the mistyped and not-a-reference cases) stays as written."""
    with build_pg_connection(register_vec=False, db_target=DB_TARGET, tenant_id=current_tenant()) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT DISTINCT metadata->>'jira_ref', metadata->'labels' FROM {table} WHERE metadata ? 'jira_ref';")
            rows = cur.fetchall()
    to_jira = {label[5:]: ref for ref, labels in rows for label in (labels or []) if label.startswith("seed-")}
    text = GOLDEN_FILE.read_text()
    return json.loads(re.sub(r"\bDBRE-\d+\b", lambda m: to_jira.get(m.group(0), m.group(0)), text))


@pytest.fixture(scope="module")
def followup_run() -> dict:
    # Like the triage eval: scores only mean something against ingested data, so refuse an empty store and record what was ingested
    fingerprint, documents = ingest_fingerprint(to_pg_table_name(CFG.store.sources_table, CFG.store.schema_name), DB_TARGET)
    if documents == 0:
        pytest.fail(f"Nothing ingested. Run: python -m tools.ingest --source jira|confluence --db-target {DB_TARGET}")
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    opened = run_incident(INCIDENT_SYMPTOM, CFG, graph=graph, thread_id="base")
    cases = golden_cases(to_pg_table_name(CFG.store.tickets_table, CFG.store.schema_name))
    if not any(case["tool_args"]["get_ticket"]["record_id"] in opened.get("references", "")
               for case in cases if case["id"] == "compare-ticket"):
        pytest.fail("The eval incident no longer approves the ticket seeded as DBRE-118; the golden questions assume it.")

    gate = opened["gate"]
    approved_ids = [*gate.relevant_jira_ids, *([gate.relevant_standard_id] if gate.relevant_standard_id else [])]
    judge = functools.partial(judge_hedge, approved_ids=approved_ids)
    rows = []
    for case in cases:
        thread_id = f"case-{case['id']}"   # every question starts from the same opened incident
        graph.update_state({"configurable": {"thread_id": thread_id}}, opened, as_node="guidance")
        run_followup(graph, case["question"], thread_id=thread_id)
        messages = graph.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
        trajectory = extract_trajectory(messages)
        rows.append({
            "id": case["id"], "question": case["question"],
            "calls": trajectory.calls, "rounds": trajectory.rounds, "answer": trajectory.answer,
            "checks": score_case(case, trajectory, CFG.conversation.max_tool_rounds, CFG.conversation.max_tool_calls, judge=judge),
        })

    metrics = compute_followup_metrics(rows)
    run = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "db_target": DB_TARGET, "agent_model": CFG.conversation.agent_model, "seed_fingerprint": fingerprint,   # hash of the ingested documents (the key name predates ingestion)
        "incident": INCIDENT_SYMPTOM, "cases": len(rows), "metrics": metrics, "thresholds": THRESHOLDS, "rows": rows,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"latest-{DB_TARGET}-claude-followup.json").write_text(json.dumps(run, indent=2) + "\n")

    print(f"\n=== Follow-up trajectory eval [{DB_TARGET} | {CFG.conversation.agent_model}] — {len(rows)} cases ===")
    for name, value in metrics.items():
        limit = THRESHOLDS.get(name)
        print(f"  {name:<22} {value:.2%}" + (f"  (min {limit})" if limit else ""))
    for r in rows:
        if not r["checks"]["passed"]:
            failed = [k for k, v in r["checks"].items() if v is False]
            print(f"  FAIL {r['id']:<16} failed={failed} tools={[c['name'] for c in r['calls']]} rounds={r['rounds']}")
    return run


@pytest.mark.parametrize("metric", list(THRESHOLDS))
def test_followup_metric(followup_run, metric):
    assert followup_run["metrics"][metric] >= THRESHOLDS[metric]
