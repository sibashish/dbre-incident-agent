# Incident graph (draft, E-017)

Sketch of `incident_agent_langgraph.py` before it is built. Section 3 (follow-ups) is left out; that is step 6, a separate ReAct loop.

```mermaid
flowchart TD
    START([START]) --> plan
    plan["plan<br/>engine detection"] -.->|"Send, one per source (parallel)"| search_source
    search_source["search_source<br/>vector search, engine filter, rerank if the source asks<br/>(DB, embeddings)"] --> join
    join["join<br/>reducer merge_hits collected every branch"] --> gate
    gate["gate<br/>RelevanceCheck<br/>(LLM)"] -->|is_valid_db_issue| references
    gate -->|not valid| reject
    references["references<br/>Section 1: approved playbook + tickets verbatim<br/>staleness warnings<br/>(no LLM)"] --> guidance
    guidance["guidance<br/>Section 2: symptom only, unverified<br/>(LLM)"] --> END([END])
    reject["reject<br/>off-topic / no match message<br/>(no LLM)"] --> END
```

## State

`symptom`, `engine`, `hits` (reducer `merge_hits`, one key per source), `ticket_hits`, `document_hits`, `gate`, `references`, `guidance`, `rejection`

Sources come from `search_sources(cfg)` (tickets, documents). A new table (scanned documents, CSV/spreadsheets) is one more `SearchSource`; the graph does not change. The gate still reads only tickets and playbooks until its schema is generalised.

## Edges

- Fixed: `START → plan`, `search_source → join → gate`, `references → guidance → END`, `reject → END`
- Fan-out after `plan`: `Send` per source
- Conditional after `gate`: valid DB issue → `references`, else → `reject`

## Check after building

`graph.get_graph().draw_mermaid()` must match the diagram above; any difference is a bug.
