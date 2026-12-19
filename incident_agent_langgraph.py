"""Section 1 and 2 of the incident assistant as a LangGraph graph (E-017, steps 1-5).

Each node wraps the same step functions as run_retrieval_and_gate() and run_query() in
vectordb_rag_troubleshooting.py; the graph only decides the order. Design sketch: docs/incident-graph.md.
Section 3 (follow-ups) is left out: it becomes a ReAct loop in step 6.

    python incident_agent_langgraph.py "MySQL replica lag keeps growing"
    python incident_agent_langgraph.py --draw
"""
import sys
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from config import AppConfig, load_config
from helper.llm import call_llm
from helper.reranker_helper import is_reranker_enabled, rerank_with_cross_encoder
from vectordb_rag_troubleshooting import (
    GUIDANCE_SYSTEM_INSTRUCTION,
    RelevanceCheck,
    build_guidance_prompt,
    check_relevance,
    compose_internal_references,
    detect_engine_family,
    query_candidates,
    verify_stores_ready,
)

OFF_TOPIC_MESSAGE = "Off-topic query detected: This assistant only handles database and cloud infrastructure troubleshooting."


class IncidentState(TypedDict, total=False):
    """What flows between the nodes; each node returns only the keys it sets."""
    symptom: str
    engine: str | None
    ticket_hits: list[dict]
    document_hits: list[dict]
    gate: RelevanceCheck
    references: str
    guidance: str
    rejection: str


def build_incident_graph(cfg: AppConfig, with_guidance: bool = True):
    """Wires the nodes and edges; cfg is captured by each node so the state stays small.

    with_guidance=False makes the guidance node a no-op, so the evals (which score retrieval and the gate only)
    finish every run normally without spending an LLM call per case."""

    def retrieve(state: IncidentState) -> IncidentState:
        """Engine detection, hybrid tickets and dense playbooks, engine filter, cross-encoder rerank of tickets."""
        symptom = state["symptom"]
        tickets_cfg, documents_cfg, engine_cfg = cfg.retrieval.tickets, cfg.retrieval.documents, cfg.retrieval.engine_filter
        rerank_on = is_reranker_enabled(cfg.reranker.enabled)

        engine = detect_engine_family(symptom) if engine_cfg.enabled else None
        ticket_hits = query_candidates(
            symptom,
            table_name=cfg.store.tickets_table,
            search_mode=tickets_cfg.search_mode,
            top_k=cfg.reranker.fetch_k if rerank_on else tickets_cfg.top_k,
            engine=engine,
            overfetch_factor=engine_cfg.overfetch_factor,
            store=cfg.store,
        )
        document_hits = query_candidates(
            symptom,
            table_name=cfg.store.documents_table,
            search_mode=documents_cfg.search_mode,
            top_k=documents_cfg.top_k,
            engine=engine,
            overfetch_factor=engine_cfg.overfetch_factor,
            store=cfg.store,
        )
        if rerank_on:  # playbooks keep vector order: the reranker ranked them worse on the golden set
            ticket_hits = rerank_with_cross_encoder(
                symptom,
                ticket_hits,
                top_k=tickets_cfg.top_k,
                model_name=cfg.reranker.model,
                revision=cfg.reranker.revision,
            )
        return {"engine": engine, "ticket_hits": ticket_hits, "document_hits": document_hits}

    def gate(state: IncidentState) -> IncidentState:
        """RelevanceCheck: database issue or not, which tickets solve it, at most one playbook."""
        decision = check_relevance(
            state["symptom"],
            ticket_hits=state["ticket_hits"],
            document_hits=state["document_hits"],
            implementation=cfg.gate.implementation,
            langchain_model=cfg.gate.langchain_model,
            llm_provider=cfg.llm.provider,
        )
        return {"gate": decision}

    def route_after_gate(state: IncidentState) -> Literal["references", "reject"]:
        return "references" if state["gate"].is_valid_db_issue else "reject"

    def references(state: IncidentState) -> IncidentState:
        """Section 1: only what the gate picked from the retrieved candidates, shown as stored (no LLM)."""
        decision = state["gate"]
        matched_standard = next(
            (hit for hit in state["document_hits"] if hit["metadata"].get("standard_id") == decision.relevant_standard_id), None
        )
        allowed_ids = set(decision.relevant_jira_ids)
        verified_jiras = [hit for hit in state["ticket_hits"] if hit["metadata"].get("jira_ref") in allowed_ids]
        text = compose_internal_references(
            matched_standard,
            verified_jiras,
            engine=state["engine"],
            stale_after_days=cfg.display.stale_after_days,
        )
        return {"references": text}

    def guidance(state: IncidentState) -> IncidentState:
        """Section 2: general model knowledge from the symptom only, so a stale runbook cannot leak in.
        Web search is not part of the graph yet (it stays in IncidentSession.generate_first_guidance)."""
        if not with_guidance:
            return {}
        answer = call_llm(
            prompt=build_guidance_prompt(state["symptom"]),
            system_instruction=GUIDANCE_SYSTEM_INSTRUCTION,
            temperature=0.1,
            provider=cfg.llm.provider,
        )
        return {"guidance": answer}

    def reject(state: IncidentState) -> IncidentState:
        return {"rejection": OFF_TOPIC_MESSAGE}

    graph = StateGraph(IncidentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("gate", gate)
    graph.add_node("references", references)
    graph.add_node("guidance", guidance)
    graph.add_node("reject", reject)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "gate")
    graph.add_conditional_edges("gate", route_after_gate, {"references": "references", "reject": "reject"})
    graph.add_edge("references", "guidance")
    graph.add_edge("guidance", END)
    graph.add_edge("reject", END)
    return graph.compile()


def run_incident(symptom: str, cfg: AppConfig) -> IncidentState:
    """One incident through the graph (Sections 1 and 2)."""
    return build_incident_graph(cfg).invoke({"symptom": symptom})


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    cfg = load_config(overrides=[])
    if args == ["--draw"]:
        print(build_incident_graph(cfg).get_graph().draw_mermaid())
        return
    symptom = " ".join(args).strip() or input("Enter the symptom of the database error: ").strip()
    verify_stores_ready(store=cfg.store)
    result = run_incident(symptom, cfg=cfg)
    if "rejection" in result:
        print("\n" + result["rejection"])
        return
    print("\n" + result["references"])
    print("\n=== SECTION 2: AI GUIDANCE (general model knowledge, NOT verified against internal sources) ===\n")
    print(result["guidance"])


if __name__ == "__main__":
    main()
