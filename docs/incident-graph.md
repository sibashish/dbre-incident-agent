# Incident graph (draft, E-017)

Sketch of `incident_agent_langgraph.py` before it is built. Section 3 (follow-ups) is left out; that is step 6, a separate ReAct loop.

```mermaid
flowchart TD
    START([START]) --> retrieve
    retrieve["retrieve<br/>hybrid runbooks + dense playbooks<br/>engine filter, reranker<br/>(DB, embeddings)"] --> gate
    gate["gate<br/>RelevanceCheck<br/>(LLM)"] -->|is_valid_db_issue| references
    gate -->|not valid| reject
    references["references<br/>Section 1: approved playbook + tickets verbatim<br/>staleness warnings<br/>(no LLM)"] --> guidance
    guidance["guidance<br/>Section 2: symptom only, unverified<br/>(LLM)"] --> END([END])
    reject["reject<br/>off-topic / no match message<br/>(no LLM)"] --> END
```

## State

`symptom`, `candidates`, `gate_result`, `references`, `guidance`

## Edges

- Fixed: `START → retrieve → gate`, `references → guidance → END`, `reject → END`
- Conditional after `gate`: valid DB issue → `references`, else → `reject`

## Check after building

`graph.get_graph().draw_mermaid()` must match the diagram above; any difference is a bug.
