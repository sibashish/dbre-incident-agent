# Incident graph (draft, E-017)

Sketch of `incident_agent_langgraph.py`. Section 3 (follow-ups) runs on the same graph: each question is a new run on the incident's `thread_id`.

```mermaid
flowchart TD
    START([START]) -->|symptom| plan
    START -->|question, no approved incident| no_incident
    START -->|question, plain mode| followup
    START -->|question, react mode| ask
    plan["plan<br/>engine detection"] -.->|"Send, one per source (parallel)"| search_source
    search_source["search_source<br/>vector search, engine filter, rerank if the source asks<br/>(DB, embeddings)"] --> join
    join["join<br/>reducer merge_hits collected every branch"] --> gate
    gate["gate<br/>RelevanceCheck<br/>(LLM)"] -->|is_valid_db_issue| references
    gate -->|not valid| reject
    references["references<br/>Section 1: approved playbook + tickets verbatim<br/>staleness warnings<br/>(no LLM)"] --> lookup_sources
    lookup_sources["lookup_sources<br/>kb_sources rows of the approved records<br/>(DB)"] --> guidance
    guidance["guidance<br/>Section 2: symptom only, unverified<br/>web search on: redacted symptom, allowlisted sites<br/>(LLM)"] --> END([END])
    reject["reject<br/>off-topic / no match message<br/>(no LLM)"] --> END
    no_incident["no_incident<br/>nothing to follow up"] --> END
    followup["followup (plain)<br/>one LLM call with the windowed history"] --> END
    followup -->|"more than summarize_after messages"| summarize_history
    ask["ask<br/>question joins the messages"] --> agent
    agent["agent (react)<br/>chat model with read-only tools"] -->|tool calls| tools
    tools["tools<br/>search_runbooks, search_playbooks,<br/>get_ticket, new_search"] --> agent
    agent -->|answer| END
    agent -->|"more than summarize_after messages"| summarize_history
    summarize_history["summarize_history<br/>summary + RemoveMessage<br/>(LLM)"] --> END
```

## State

`symptom`, `engine`, `hits` (reducer `merge_hits`, one key per source), `ticket_hits`, `document_hits`, `gate`, `references`, `source_rows`, `guidance`, `rejection`; for Section 3: `question`, `messages` (reducer `add_messages`), `summary`, `reply`

Sources come from `search_sources(cfg)` (tickets, documents). A new table (scanned documents, CSV/spreadsheets) is one more `SearchSource`; the graph does not change. The gate returns one approval per source (`RelevanceCheck.approvals`); a new source sets its gate fields on the `SearchSource` (`id_key`, `heading`, `id_label`, `max_approved`, `rule`). Section 1 renders only the playbook and tickets until a renderer for the new source is added.

## Edges

- Fixed: `search_source → join → gate`, `references → lookup_sources → guidance → END`, `reject → END`, `ask → agent`, `tools → agent`, `summarize_history → END`
- Conditional at `START` (`route_start`): symptom → `plan`; question → `no_incident`, `followup` or `ask` (config `conversation.followup_mode`)
- Conditional after `followup` and `agent`: too many messages → `summarize_history`; the agent also loops to `tools` while it calls tools
- Fan-out after `plan`: `Send` per source
- Conditional after `gate`: valid DB issue → `references`, else → `reject`

## Planned: checked answer (not in the diagram yet)

Between `gate` and `references` (design: section 8a of `design-ingestion-retrieval-evaluation.md`): `ensure_version` (Python reads the version from the symptom; if missing it calls `interrupt()` and the API answers `needs_version`), `check_ticket` (LLM, verdict from the comments), `check_document` (Python checks first, then LLM against the version), and an addendum listing the other relevant records unchecked. State gains `engine_version`, `ticket_check`, `document_check`. Update the diagram and this file when the nodes are built.

## Check after building

`graph.get_graph().draw_mermaid()` must match the diagram above; any difference is a bug.
