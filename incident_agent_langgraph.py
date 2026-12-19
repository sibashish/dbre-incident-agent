"""Section 1 and 2 of the incident assistant as a LangGraph graph (E-017, steps 1-5).

Each node wraps the same step functions as run_retrieval_and_gate() and run_query() in
vectordb_rag_troubleshooting.py; the graph only decides the order. Design sketch: docs/incident-graph.md.
Section 3 (follow-ups) is left out: it becomes a ReAct loop in step 6.

    python incident_agent_langgraph.py "MySQL replica lag keeps growing"
    python incident_agent_langgraph.py --draw
"""
import sys
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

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


@dataclass(frozen=True)
class SearchSource:
    """One searchable table. The graph runs one parallel search per entry, so a new table is a new entry here."""
    name: str                # key in IncidentState.hits
    table: str
    search_mode: str
    top_k: int
    rerank: bool = False     # cross-encoder over an over-fetched candidate list (needs reranker.fetch_k >= top_k)


def search_sources(cfg: AppConfig) -> list[SearchSource]:
    """Tickets and playbooks today; scanned documents and CSV/spreadsheet tables become more entries."""
    return [
        SearchSource("tickets", cfg.store.tickets_table, cfg.retrieval.tickets.search_mode, cfg.retrieval.tickets.top_k, rerank=True),
        SearchSource("documents", cfg.store.documents_table, cfg.retrieval.documents.search_mode, cfg.retrieval.documents.top_k),
    ]


def merge_hits(current: dict[str, list[dict]], new: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Reducer: parallel searches each return {source name: hits}; merging by key makes the result independent of finish order."""
    return {**current, **new}


class IncidentState(TypedDict, total=False):
    """What flows between the nodes; each node returns only the keys it sets."""
    symptom: str
    engine: str | None
    source: SearchSource                                # input of one search_source branch (set by Send)
    hits: Annotated[dict[str, list[dict]], merge_hits]  # written by the parallel searches
    ticket_hits: list[dict]
    document_hits: list[dict]
    gate: RelevanceCheck
    references: str
    guidance: str
    rejection: str


def build_incident_graph(cfg: AppConfig, with_guidance: bool = True, sources: list[SearchSource] | None = None):
    """Wires the nodes and edges; cfg is captured by each node so the state stays small.

    with_guidance=False makes the guidance node a no-op, so the evals (which score retrieval and the gate only)
    finish every run normally without spending an LLM call per case.
    sources defaults to search_sources(cfg); tests pass more to show that the graph does not change."""
    sources = search_sources(cfg) if sources is None else sources

    def plan(state: IncidentState) -> IncidentState:
        """Engine detection: the one thing every search needs to agree on."""
        engine_on = cfg.retrieval.engine_filter.enabled
        return {"engine": detect_engine_family(state["symptom"]) if engine_on else None}

    def fan_out(state: IncidentState) -> list[Send]:
        """One search_source branch per source; LangGraph runs them in parallel."""
        return [Send("search_source", {**state, "source": source}) for source in sources]

    def search_source(state: IncidentState) -> IncidentState:
        """One table: vector search, engine filter, and the cross-encoder rerank if the source asks for it."""
        source, symptom = state["source"], state["symptom"]
        rerank_on = source.rerank and is_reranker_enabled(cfg.reranker.enabled)
        hits = query_candidates(
            symptom,
            table_name=source.table,
            search_mode=source.search_mode,
            top_k=cfg.reranker.fetch_k if rerank_on else source.top_k,
            engine=state["engine"],
            overfetch_factor=cfg.retrieval.engine_filter.overfetch_factor,
            store=cfg.store,
        )
        if rerank_on:
            hits = rerank_with_cross_encoder(
                symptom,
                hits,
                top_k=source.top_k,
                model_name=cfg.reranker.model,
                revision=cfg.reranker.revision,
            )
        return {"hits": {source.name: hits}}

    def join(state: IncidentState) -> IncidentState:
        """All searches are done: expose the two sources the gate and Section 1 read today under their own keys."""
        return {"ticket_hits": state["hits"].get("tickets", []), "document_hits": state["hits"].get("documents", [])}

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
    graph.add_node("plan", plan)
    graph.add_node("search_source", search_source)
    graph.add_node("join", join)
    graph.add_node("gate", gate)
    graph.add_node("references", references)
    graph.add_node("guidance", guidance)
    graph.add_node("reject", reject)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", fan_out, ["search_source"])
    graph.add_edge("search_source", "join")
    graph.add_edge("join", "gate")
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
