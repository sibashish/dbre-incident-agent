"""Stage eval 1: retrieval. After vector search + engine filter, is the right record among the
candidates, and how high?
                                                                                              
No LLM is called: fast, free and deterministic (embeddings come from the cache).
Run from the repo root:  python -m evals.stage_evals.retrieval_eval
"""

import json
from pathlib import Path

from dotenv import load_dotenv

from config import load_config
from vectordb_rag_troubleshooting import detect_engine_family, query_candidates

TOP_K = 3
#GOLDEN_FILE = Path(__file__).resolve().parent / "golden_sample.json"   # 6 practice cases; later: parent.parent / "triage_golden.json"
GOLDEN_FILE = Path(__file__).resolve().parent.parent / "triage_golden.json"   # all 61 cases

def load_golden_cases(path: Path) -> list[dict]:
    """The labelled test cases: query, expected / forbidden tickets, acceptable playbooks."""
    return json.loads(path.read_text())

def to_ranked_ids(hits: list[dict], id_key: str) -> list[str]:
    """Search hits -> their IDs in rank order (id_key: 'jira_ref' for tickets, 'standard_id' for playbooks)."""
    return [hit["metadata"][id_key] for hit in hits]


def run_case(case: dict, cfg, k: int = TOP_K) -> dict:
    """Runs the search step (vector search + engine filter) for one case; returns the case plus the ranked IDs."""
    engine = detect_engine_family(case["query"])
    ticket_hits = query_candidates(
        case["query"],
        table_name=cfg.store.tickets_table,
        search_mode=cfg.retrieval.tickets.search_mode,
        top_k=k,
        engine=engine,
        overfetch_factor=cfg.retrieval.engine_filter.overfetch_factor,
        store=cfg.store,
    )
    playbook_hits = query_candidates(
        case["query"],
        table_name=cfg.store.documents_table,
        search_mode=cfg.retrieval.documents.search_mode,
        top_k=k,
        engine=engine,
        overfetch_factor=cfg.retrieval.engine_filter.overfetch_factor,
        store=cfg.store,
    )
    return {
        **case,
        "engine": engine,
        "ticket_ids": to_ranked_ids(ticket_hits, "jira_ref"),
        "playbook_ids": to_ranked_ids(playbook_hits, "standard_id"),
    }
    
def score_ranking(ranked_ids: list[str], expected_ids: list[str], k: int, need_all: bool = True) -> dict:
    """Grades one ranking. need_all=True: recall needs every expected ID in the top k      (tickets);
    need_all=False: any one is enough (playbooks, where only one is needed).
    """                
    top_k = ranked_ids[:k]
    if need_all:
        recall = int(set(expected_ids) <= set(top_k))
    else:
        recall = int(bool(set(expected_ids) & set(top_k)))
    hit_at_1 = int(bool(top_k) and top_k[0] in expected_ids)
    reciprocal_rank = 0.0
    for position, record_id in enumerate(top_k, start=1):
        if record_id in expected_ids:
            reciprocal_rank = 1 / position
            break
    return {"recall_at_k": recall, "hit_at_1": hit_at_1, "reciprocal_rank": reciprocal_rank}

def eval_retrieval(cases: list[dict], cfg, k: int = TOP_K) -> list[dict]:
    """Runs and scores every case; one row per case (run_case's output plus the scores)."""
    rows = []
    for case in cases:
        row = run_case(case, cfg, k)
        row["ticket_scores"] = score_ranking(row["ticket_ids"], row["expected_jira"], k,
need_all=True)
        row["playbook_scores"] = score_ranking(row["playbook_ids"],
row["acceptable_standards"], k, need_all=False)
        row["forbidden_at_1"] = int(bool(row["ticket_ids"]) and row["ticket_ids"][0] in
row["forbidden_jira"])
        rows.append(row)
    return rows

def _average(rows: list[dict], scores_key: str) -> dict:
    count = len(rows)
    return {
        "recall_at_k": sum(r[scores_key]["recall_at_k"] for r in rows) / count,
        "hit_at_1": sum(r[scores_key]["hit_at_1"] for r in rows) / count,
        "mrr": sum(r[scores_key]["reciprocal_rank"] for r in rows) / count,
        "cases": count,
    }


def summarize_retrieval(rows: list[dict]) -> dict:
    """Averages over the cases that have right answers; forbidden@1 over cases with forbidden
tickets (not no_runbook)."""
    ticket_rows = [r for r in rows if r["expected_jira"]]
    playbook_rows = [r for r in rows if r["acceptable_standards"]]
    forbidden_rows = [r for r in rows if r["forbidden_jira"] and r["group"] != "no_runbook"]
    return {
        "tickets": _average(ticket_rows, "ticket_scores"),
        "playbooks": _average(playbook_rows, "playbook_scores"),
        "forbidden_at_1": sum(r["forbidden_at_1"] for r in forbidden_rows) / len(forbidden_rows),
        "forbidden_cases": len(forbidden_rows),
    }


def display_retrieval_report(summary: dict, rows: list[dict], k: int = TOP_K) -> None:
    """Prints the metric table, then every miss (where the learning is)."""
    print(f"\n=== Retrieval eval (search + engine filter, top {k}, no reranker, no LLM): {len(rows)} cases ===")
    print(f"{'':<11}{'recall@' + str(k):>10}{'hit@1':>9}{'MRR':>8}{'cases':>7}")
    for name in ("tickets", "playbooks"):
        s = summary[name]
        print(f"{name:<11}{s['recall_at_k']:>9.1%} {s['hit_at_1']:>8.1%} {s['mrr']:>7.3f}{s['cases']:>7}")
    print(f"forbidden ticket ranked first: {summary['forbidden_at_1']:.1%} of {summary['forbidden_cases']} cases")

    print("\nMisses:")
    any_miss = False
    for r in rows:
        if r["expected_jira"] and (not r["ticket_scores"]["recall_at_k"] or not r["ticket_scores"]["hit_at_1"]):
            print(f"  ticket   {r['id']}: got {r['ticket_ids']}, expected {r['expected_jira']} | {r['query'][:60]}")
            any_miss = True
        if r["acceptable_standards"] and not r["playbook_scores"]["hit_at_1"]:
            print(f"  playbook {r['id']}: got {r['playbook_ids']}, acceptable {r['acceptable_standards']}")
            any_miss = True
        if r["forbidden_at_1"] and r["group"] != "no_runbook":   # no_runbook: every ticket is "forbidden"; the gate handles those
            print(f"  FORBIDDEN first {r['id']}: got {r['ticket_ids']} | {r['query'][:60]}")
            any_miss = True
    if not any_miss:
        print("  none")


def main() -> None:
    load_dotenv(".env")
    cfg = load_config(environ={})                       # the shipped defaults, so runs are comparable
    cases = load_golden_cases(GOLDEN_FILE)
    rows = eval_retrieval(cases, cfg, k=TOP_K)
    summary = summarize_retrieval(rows)
    display_retrieval_report(summary, rows, k=TOP_K)


if __name__ == "__main__":
    main()
