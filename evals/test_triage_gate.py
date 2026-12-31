"""
Golden-set evaluation of the RelevanceCheck gate in vectordb_rag_troubleshooting.py.

Gate outputs come from an LLM and vary slightly between runs, so the tests assert
aggregate accuracy thresholds rather than failing on any single case.

Run (makes ~75 Gemini calls against the selected backend):
    RUN_EVALS=1 pytest evals/ -s
    RUN_EVALS=1 EVAL_DB_TARGET=pinecone pytest evals/ -s
    RUN_EVALS=1 LLM_PROVIDER=claude pytest evals/ -s

After the report, evals/compare_baseline.py prints this run against the committed baseline.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evals.compare_baseline import print_comparison
from config import load_config
from helper.reranker_helper import is_reranker_enabled, to_reranker_label
from helper.ingestion_store import ingest_fingerprint
from incident_agent_langgraph import build_incident_graph
from vectordb_rag_troubleshooting import run_retrieval_and_gate, to_pg_table_name

EVAL_DIR = Path(__file__).parent
GOLDEN_FILE = EVAL_DIR / "triage_golden.json"
RESULTS_DIR = EVAL_DIR / "results"
DB_TARGET = os.getenv("EVAL_DB_TARGET", "docker")
# Settings for the whole run: config/default.yaml + environment overrides (LLM_PROVIDER, RERANKER, GATE_IMPL, ...)
# EVAL_STRATEGIES=none|sentence_window|auto_merge|auto_merge+sentence_window runs one cell of the context strategy matrix (own results file)
STRATEGIES = os.getenv("EVAL_STRATEGIES", "")
CFG = load_config(overrides=[f"store.target={DB_TARGET}",
                             *([f"retrieval.context.strategies={[] if STRATEGIES == 'none' else STRATEGIES.split('+')}".replace("'", "")] if STRATEGIES else [])])
LLM_PROVIDER = CFG.llm.provider
BASE_RUN_NAME = DB_TARGET if LLM_PROVIDER == "gemini" else f"{DB_TARGET}-{LLM_PROVIDER}"
# The reranker is on by default; runs without it get their own results file, compared with the default baseline
GATE_IMPL = CFG.gate.implementation   # "langchain" runs the LangChain structured-output gate (comparison only)
RUN_NAME = BASE_RUN_NAME if is_reranker_enabled(CFG.reranker.enabled) else f"{BASE_RUN_NAME}-norerank"
if GATE_IMPL != "hand":   # own results file, still compared against the hand-built baseline
    RUN_NAME = f"{RUN_NAME}-{GATE_IMPL}"
# EVAL_RUNNER=graph runs retrieve -> gate through the LangGraph graph (E-017); own results file, compared with the hand-built baseline
RUNNER = os.getenv("EVAL_RUNNER", "hand")
if RUNNER == "graph":
    RUN_NAME = f"{RUN_NAME}-graph"
if STRATEGIES:
    RUN_NAME = f"{RUN_NAME}-ctx-{STRATEGIES.replace('+', '-')}"
RERANKER = to_reranker_label(CFG.reranker.enabled, CFG.reranker.model, CFG.reranker.revision)
# Pin Gemini to one model so rate-limit fallbacks can't silently change what a run measures.
# flash-lite is the model that answered the committed Gemini baselines; override with GEMINI_MODEL.
EVAL_GEMINI_MODEL = os.environ.setdefault("GEMINI_MODEL", "gemini-3.5-flash-lite")
LLM_MODEL = EVAL_GEMINI_MODEL if LLM_PROVIDER == "gemini" else "claude fallback chain"

THRESHOLDS = {
    "scope_accuracy": 0.95,
    "jira_recall": 0.80,
    "forbidden_jira_rate": 0.10,
    "no_runbook_clean_rate": 0.66,
    "standard_precision": 0.80,
    "standard_recall": 0.70,
}

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_EVALS") != "1",
    reason="LLM evals call a paid/rate-limited LLM API; set RUN_EVALS=1 to run them.",
)


def _rate(hits: int, total: int) -> float:
    return round(hits / total, 4) if total else 1.0


def _retrieved_standards(row: dict) -> list[str]:
    """Standard candidates shown to the gate (results saved before top-3 retrieval only have one)."""
    return row.get("retrieved_standards") or [row["retrieved_standard"]]


def compute_metrics(rows: list[dict]) -> dict:
    """Aggregates per-case rows into gate metrics (also usable on saved results JSON)."""
    valid_rows = [r for r in rows if r["expect_valid"] and r["got_valid"]]
    recall_rows = [r for r in rows if r["expected_jira"]]
    forbidden_rows = [r for r in rows if r["forbidden_jira"] and r["group"] != "no_runbook"]
    no_runbook_rows = [r for r in rows if r["group"] == "no_runbook"]
    standard_rows = [r for r in valid_rows if r["attached_standard"]]
    # Ranking metrics: what a reranker changes directly (the gate only sees the top 3, closest first)
    standard_rank_rows = [r for r in rows if r["acceptable_standards"]]
    forbidden_rank_rows = [r for r in forbidden_rows if r["retrieved_jira"]]
    # Cases where retrieval found a playbook whose stated scope covers the symptom, so the gate must attach it
    required_rows = [r for r in valid_rows if set(_retrieved_standards(r)) & set(r["required_standards"])]

    metrics = {
        "scope_accuracy": _rate(sum(r["expect_valid"] == r["got_valid"] for r in rows), len(rows)),
        "retrieval_recall": _rate(
            sum(set(r["expected_jira"]) <= set(r["retrieved_jira"]) for r in recall_rows), len(recall_rows)
        ),
        "jira_recall": _rate(
            sum(set(r["expected_jira"]) <= set(r["shown_jira"]) for r in recall_rows), len(recall_rows)
        ),
        "forbidden_jira_rate": _rate(
            sum(bool(set(r["forbidden_jira"]) & set(r["shown_jira"])) for r in forbidden_rows), len(forbidden_rows)
        ),
        "no_runbook_clean_rate": _rate(sum(not r["shown_jira"] for r in no_runbook_rows), len(no_runbook_rows)),
        "standard_precision": _rate(
            sum(r["attached_standard"] in r["acceptable_standards"] for r in standard_rows), len(standard_rows)
        ),
        "standard_recall": _rate(
            sum(r["attached_standard"] in r["required_standards"] for r in required_rows), len(required_rows)
        ),
        "standard_attach_rate": _rate(len(standard_rows), len(valid_rows)),
        "jira_top1_rate": _rate(
            sum(bool(r["retrieved_jira"]) and r["retrieved_jira"][0] in r["expected_jira"] for r in recall_rows), len(recall_rows)
        ),
        "forbidden_top1_rate": _rate(
            sum(r["retrieved_jira"][0] in r["forbidden_jira"] for r in forbidden_rank_rows), len(forbidden_rank_rows)
        ),
        "standard_top1_rate": _rate(
            sum(_retrieved_standards(r)[0] in r["acceptable_standards"] for r in standard_rank_rows), len(standard_rank_rows)
        ),
    }
    return metrics


def seed_keys(hits: list[dict]) -> dict[str, str]:
    """Jira key -> the key in the golden set: Jira assigned its own keys, the seed key survives as label seed-<KEY>."""
    return {h["metadata"]["jira_ref"]: next((label[5:] for label in h["metadata"].get("labels", [])
                                             if label.startswith("seed-")), h["metadata"]["jira_ref"]) for h in hits}


def run_graph_retrieval_and_gate(graph, query: str):
    """Runs the graph built without the guidance LLM call: the eval scores retrieval and the gate only."""
    state = graph.invoke({"symptom": query})
    return state["ticket_hits"], state["document_hits"], state["gate"]


@pytest.fixture(scope="module")
def eval_run() -> dict:
    # Scores only mean something against ingested data, so refuse to run on an empty store
    fingerprint, documents = ingest_fingerprint(to_pg_table_name(CFG.store.sources_table, CFG.store.schema_name), DB_TARGET)
    if documents == 0:
        pytest.fail(f"Nothing ingested. Run: python -m tools.ingest --source jira|confluence --db-target {DB_TARGET}")
    cases = json.loads(GOLDEN_FILE.read_text())
    rows = []
    graph = build_incident_graph(CFG, with_guidance=False) if RUNNER == "graph" else None
    for case in cases:
        if graph:
            runbook_hits, standard_hits, gate = run_graph_retrieval_and_gate(graph, case["query"])
        else:
            runbook_hits, standard_hits, gate = run_retrieval_and_gate(case["query"], cfg=CFG)
        to_golden = seed_keys(runbook_hits)
        retrieved = [to_golden[h["metadata"]["jira_ref"]] for h in runbook_hits]
        # Mirror run_query: only gate-approved IDs that were actually retrieved are shown.
        shown = [to_golden[j] for j in gate.relevant_jira_ids if j in to_golden]
        retrieved_standards = [h["metadata"].get("standard_id") for h in standard_hits]
        # Mirror run_query: only a gate-picked standard that was actually retrieved is attached.
        attached_standard = gate.relevant_standard_id if gate.relevant_standard_id in retrieved_standards else None
        rows.append(
            {
                "id": case["id"],
                "group": case["group"],
                "holdout": case.get("holdout", False),
                "expect_valid": case["expect_valid"],
                "got_valid": gate.is_valid_db_issue,
                "retrieved_jira": retrieved,
                "shown_jira": shown,
                "expected_jira": case["expected_jira"],
                "forbidden_jira": case["forbidden_jira"],
                "retrieved_standard": retrieved_standards[0],
                "retrieved_standards": retrieved_standards,
                "attached_standard": attached_standard,
                "acceptable_standards": case["acceptable_standards"],
                "required_standards": case["required_standards"],
                # Cross-encoder score (0-1) of the top ticket; None without the reranker
                "top_rerank_jira": runbook_hits[0].get("rerank_score") if runbook_hits else None,
            }
        )

    metrics = compute_metrics(rows)
    # Held-out cases are never used for tuning, so this subset shows how the gate generalizes
    holdout_rows = [r for r in rows if r.get("holdout")]
    holdout_metrics = compute_metrics(holdout_rows) if holdout_rows else {}

    run = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "db_target": DB_TARGET,
        "llm_provider": LLM_PROVIDER,
        "llm_model": LLM_MODEL,
        "gate_impl": GATE_IMPL,
        "runner": RUNNER,
        "reranker": RERANKER,
        "engine_filter": "on" if CFG.retrieval.engine_filter.enabled else "off",
        "seed_fingerprint": fingerprint,   # hash of the ingested documents (the key name predates ingestion)
        "context": CFG.retrieval.context.model_dump(),
        "cases": len(rows),
        "metrics": metrics,
        "holdout_cases": len(holdout_rows),
        "holdout_metrics": holdout_metrics,
        "thresholds": THRESHOLDS,
        "rows": rows,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    results_path = RESULTS_DIR / f"latest-{RUN_NAME}.json"
    results_path.write_text(json.dumps(run, indent=2) + "\n")

    reranker_tag = "" if RERANKER == "off" else f" | rerank {RERANKER}"
    reranker_tag += "" if CFG.retrieval.engine_filter.enabled else " | engine filter off"
    print(f"\n=== RelevanceCheck Gate Eval [{DB_TARGET} | {LLM_PROVIDER} | {LLM_MODEL}{reranker_tag}] — {len(rows)} cases ===")
    for name, value in metrics.items():
        limit = THRESHOLDS.get(name)
        bound = "" if limit is None else (f"  (max {limit})" if name == "forbidden_jira_rate" else f"  (min {limit})")
        print(f"  {name:<24} {value:.2%}{bound}")
    if holdout_metrics:
        print(f"  --- held-out subset ({len(holdout_rows)} cases, never used for tuning; info only) ---")
        for name in ("scope_accuracy", "jira_recall", "forbidden_jira_rate", "standard_precision", "standard_recall"):
            print(f"  {name:<24} {holdout_metrics[name]:.2%}")
    misses = [
        r for r in rows
        if r["expect_valid"] != r["got_valid"]
        or not set(r["expected_jira"]) <= set(r["shown_jira"])
        or set(r["forbidden_jira"]) & set(r["shown_jira"])
        or (r["attached_standard"] and r["attached_standard"] not in r["acceptable_standards"])
        or (r["got_valid"] and set(_retrieved_standards(r)) & set(r["required_standards"]) and r["attached_standard"] not in r["required_standards"])
    ]
    for r in misses:
        print(
            f"  MISS {r['id']:<12} valid={r['got_valid']} retrieved={r['retrieved_jira']} "
            f"shown={r['shown_jira']} expected={r['expected_jira']} std={r['attached_standard']}"
        )
    print_comparison(results_path, baseline_path=RESULTS_DIR / f"latest-{BASE_RUN_NAME}.json")
    return run


def test_scope_accuracy(eval_run):
    assert eval_run["metrics"]["scope_accuracy"] >= THRESHOLDS["scope_accuracy"]


def test_jira_recall(eval_run):
    assert eval_run["metrics"]["jira_recall"] >= THRESHOLDS["jira_recall"]


def test_forbidden_jira_rate(eval_run):
    assert eval_run["metrics"]["forbidden_jira_rate"] <= THRESHOLDS["forbidden_jira_rate"]


def test_no_runbook_clean_rate(eval_run):
    assert eval_run["metrics"]["no_runbook_clean_rate"] >= THRESHOLDS["no_runbook_clean_rate"]


def test_standard_precision(eval_run):
    assert eval_run["metrics"]["standard_precision"] >= THRESHOLDS["standard_precision"]


def test_standard_recall(eval_run):
    assert eval_run["metrics"]["standard_recall"] >= THRESHOLDS["standard_recall"]
