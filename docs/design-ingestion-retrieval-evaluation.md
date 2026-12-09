# Design: real-source ingestion, multi-tenant retrieval and evaluation

Status: **draft for review**, 2026-12-08 (updated 2026-12-09: Word, Excel and Google Sheets, section 3.5; collections, ServiceNow and per-category answers, sections 2b and 3.6). Tracker items: E-023 (real Jira and Confluence), E-015 / E-016 / E-022 (LangSmith tracing, datasets, RAG-triad judges), E-017 (LangGraph flow), E-018 (deployment), plus the standing requirements (real incremental ingestion, two-tenant isolation, cost logging, monitoring).

This repo is the last public project before the private, generalised product. It should show, end to end, how a production RAG agent is built: real sources, incremental sync, tenant isolation, a measured retrieval pipeline, an LLM gate, evaluation that runs offline and in production, and the LangChain stack where it helps. Every component is a plain Python function with a config object, so models and parameters can be swapped without touching the flow, and each choice is backed by an eval rather than a guess.

---

## 1. Goals and non-goals

**Goals**
1. Ingest real Jira, ServiceNow, Confluence and Google Drive content (Google Docs and Sheets, Word and Excel files) for **two simulated customers (tenants)**, first as a full load and then incrementally (changes, obsolete documents, deletes).
2. Keep each tenant's data unreadable by the other at every layer: source credentials, storage, retrieval, traces, MCP tools; prove it with tests.
3. Separate, swappable steps: fetch → normalise → chunk → embed → store → retrieve → rerank → gate → answer → check.
4. Retrieval strategy as a parameter: fixed chunks, sentence window or auto-merging, chosen by evaluation on real documents.
5. The three RAG-triad metrics as separate, named, configurable evaluators, used by pytest, LangSmith experiments and online checks.
6. Groundedness checked on every grounded answer with a cheap local model; LLM judges only offline or sampled.
7. Token usage and cost logged per request, tenant and feature.

**Non-goals (here)**
- Write actions on Jira, Confluence or databases (read-only throughout; actions belong to the later operations agent, E-025).
- Slack ingestion (same connector pattern; add after the three sources work).
- A UI beyond the CLI and LangGraph Studio.

---

## 2. Architecture at a glance

```mermaid
flowchart LR
  subgraph Sources["Sources (per tenant)"]
    J[Jira Cloud]
    SN[ServiceNow]
    C[Confluence Cloud]
    G[Google Drive: Docs, Sheets, Word, Excel]
  end
  subgraph Ingest["Ingestion job (plain Python, scheduled)"]
    F[fetch + normalise] --> O{obsolete or deleted?}
    O -- yes --> R[retire]
    O -- no --> CH[chunk] --> E[embed] --> U[upsert]
    S[(sync_state)]
  end
  subgraph Store["Vector stores (tenant-isolated)"]
    PG[(pgvector / Aurora + RLS)]
    PC[(Pinecone namespaces)]
    QD[(Qdrant, later)]
  end
  subgraph Query["Query flow (LangGraph)"]
    Q[symptom] --> RT["retrieve per category: tickets, how-to, supporting, spreadsheets"] --> RR[rerank + narrow per category] --> GT{RelevanceCheck gate}
    GT -- off-topic --> X[reject]
    GT --> GS[summary of internal findings] --> GC[groundedness check, local model]
    GT --> S1[relevant tickets / how-to / spreadsheets / supporting, verbatim]
    Q --> S2[general outside knowledge, symptom only]
  end
  Sources --> F
  U --> Store
  R --> Store
  Store --> RT
```

Two paths, deliberately separate:
- **Ingestion** is a batch job (no LLM involved). It keeps the index in step with the sources.
- **Query** is the LangGraph agent. It reads the index for history and, optionally, calls live MCP tools for the current state of one ticket or page.

---

## 2a. Principle: the flow reads as a list of function calls

The code is **written fresh, not ported**. v1 is the reference for behaviour and for the evals, but each step is recreated as a small, named function with every relevant parameter exposed, whether or not today's run uses it. The two entry points, `run_query()` and `run_ingestion()`, are a plain sequence of those calls, so the whole flow can be read top to bottom in one screen.

The rules come from the shared standards in `Preparation/02-git-and-python-dsa/python-coding-standards.md` (naming prefixes, config, flags, tests). The ones that shape this design:

1. **One function per step, named verb + noun for what it does** (`rerank_with_cross_encoder`, `check_groundedness`), not a generic function with a mode argument.
2. **Every tunable is a parameter; values live in one place**, `config/default.yaml` loaded into Pydantic config objects. The entry points pass those objects or fields by name (`cfg=cfg.rerank`), so the YAML is the only place a value changes and every eval result records the config that produced it.
3. **Optional steps are config flags, not commented-out code.** The step stays visible in the entry point as an `if`, with a one-line reason for its default, and tests can run it with the flag on. Commented code is used only for a genuine alternative design, marked `# ALTERNATIVE (off):`.
4. **Steps return data.** Only `display_*` prints; only `ask_*` reads input.
5. **`tenant` is the first parameter** of every function that touches tenant data.
6. **Every step logs** size, latency and cost (one decorator), so the trace mirrors the entry point line by line.
7. **LangGraph comes after**: each graph node calls exactly one of these functions, so the graph wraps the same readable flow (section 10).

### 2b. Query flow (`app/run_query.py`)

Each kind of record has its own retrieval function and its own section in the answer (collections in section 3.6). Every category is searched with a generous `fetch_k`, then narrowed on its own: reranked, cut by score, capped. A category can end up with many items (past tickets), one or two (standards) or none, and the answer says so.

```python
def run_query(tenant_id: str, cfg: AppConfig) -> None:
    tenant = load_tenant(tenant_id, cfg=cfg.tenancy)

    # ── 1. Symptom ────────────────────────────────────────────────────────────
    symptom = ask_symptom(prompt="Describe the database symptom: ", max_chars=cfg.app.max_symptom_chars)
    engine = detect_engine(symptom, families=cfg.retrieval.engine_families)     # None if 0 or 2+ engines named

    # ── 2. Retrieve: one function per category, each with its own fetch_k ────
    ticket_hits      = query_ticket_history(tenant, symptom, engine=engine, cfg=cfg.search.tickets)          # kb_tickets: Jira + ServiceNow
    how_to_hits      = query_how_to_documents(tenant, symptom, engine=engine, cfg=cfg.search.how_to)         # kb_documents: runbooks, procedures, standards
    supporting_hits  = query_supporting_documents(tenant, symptom, engine=engine, cfg=cfg.search.supporting) # kb_documents: architecture, postmortems, notes
    spreadsheet_hits = query_spreadsheet_rows(tenant, symptom, engine=engine, cfg=cfg.search.spreadsheets)   # kb_spreadsheets: rows + sheet summaries

    # ── 3. Rerank each category ───────────────────────────────────────────────
    if cfg.rerank.tickets.enabled:        # on: ranks the right ticket first in every golden case
        ticket_hits = rerank_with_cross_encoder(symptom, ticket_hits, cfg=cfg.rerank.tickets)
    if cfg.rerank.how_to.enabled:         # off: v1 playbooks ranked worse with both tested rerankers; re-test on real docs
        how_to_hits = rerank_with_cross_encoder(symptom, how_to_hits, cfg=cfg.rerank.how_to)
    if cfg.rerank.supporting.enabled:     # on until an eval says otherwise
        supporting_hits = rerank_with_cross_encoder(symptom, supporting_hits, cfg=cfg.rerank.supporting)
    if cfg.rerank.spreadsheets.enabled:   # on: row text is short; the header context helps the cross-encoder
        spreadsheet_hits = rerank_with_cross_encoder(symptom, spreadsheet_hits, cfg=cfg.rerank.spreadsheets)

    # ── 4. Narrow each category: score floor, relative cut-off, cap (can be 0) ─
    ticket_hits      = narrow_candidates(ticket_hits, cfg=cfg.narrow.tickets)          # e.g. up to 5
    how_to_hits      = narrow_candidates(how_to_hits, cfg=cfg.narrow.how_to)           # e.g. up to 2
    supporting_hits  = narrow_candidates(supporting_hits, cfg=cfg.narrow.supporting)   # e.g. up to 3
    spreadsheet_hits = narrow_candidates(spreadsheet_hits, cfg=cfg.narrow.spreadsheets) # e.g. up to 3

    # ── 5. Context relevance per item (RAG triad, retrieval side) ─────────────
    if cfg.triad.on_retrieval:            # off: the reranker, the cut-offs and the gate already judge relevance
        retrieval_verdicts = check_context_relevance_per_item(
            symptom, ticket_hits + how_to_hits + supporting_hits + spreadsheet_hits,
            cfg=cfg.judges.context_relevance)
        log_verdicts(tenant, retrieval_verdicts, step="retrieval")

    # ── 6. Relevance gate: valid DB issue? which items in each category? ──────
    gate = check_relevance_gate(symptom, tickets=ticket_hits, how_to=how_to_hits,
                                supporting=supporting_hits, spreadsheets=spreadsheet_hits, cfg=cfg.gate)
    if not gate.is_valid_db_issue:
        display_rejection(gate)
        return
    approved = select_approved_records(gate, tickets=ticket_hits, how_to=how_to_hits,
                                       supporting=supporting_hits, spreadsheets=spreadsheet_hits)  # ApprovedRecords, per category

    # ── 7. Generate ───────────────────────────────────────────────────────────
    summary = None
    if cfg.answer.grounded_summary.enabled and approved.has_any():   # on: the only text grounded in internal records
        summary = summarize_approved_records(symptom, approved, cfg=cfg.answer.grounded_summary)
    guidance = generate_general_guidance(redact(symptom, cfg=cfg.redaction), cfg=cfg.answer.guidance)  # symptom only

    # ── 8. Check the answers (RAG triad, answer side) ─────────────────────────
    summary_verdict = None
    if summary and cfg.triad.on_summary:          # on, every answer, local model: cheap enough to always run
        summary_verdict = check_groundedness(summary.text, approved.all_items(), cfg=cfg.judges.groundedness_local)
    guidance_verdict = None
    if should_sample(cfg.triad.guidance_sample_rate):   # 10%: LLM judge, too costly for every answer
        guidance_verdict = check_answer_relevance(symptom, guidance.text, cfg=cfg.judges.answer_relevance)

    # ── 9. Compose and show, one section per category ─────────────────────────
    response = compose_answer(approved=approved, summary=summary, summary_verdict=summary_verdict,
                              guidance=guidance, guidance_verdict=guidance_verdict, cfg=cfg.display)
    display_response(response, cfg=cfg.display)
    log_usage(tenant, feature="query", steps=collect_step_usage())

    # ── 10. Follow-up loop (section 2d) ───────────────────────────────────────
    history = start_history(symptom, response, max_messages=cfg.conversation.max_messages)
    while True:
        followup = ask_followup(prompt="Follow-up (/help, exit): ")
        if followup.kind == "exit":
            break
        reply = answer_followup(tenant, followup, history, approved, cfg)
        display_response(reply, cfg=cfg.display)
        history = add_to_history(history, followup, reply, max_messages=cfg.conversation.max_messages)
```

The four `query_*` functions are thin, named wrappers over one shared `query_vector_db()` (section 6): each fixes its collection and category filter, so the entry point says what is being searched while the search code exists once.

**What the engineer sees** (`compose_answer`, in this order):

| # | Section | Content | Empty case |
|---|---|---|---|
| 1 | **Summary of internal findings** | grounded summary with citations (`[DBRE-104]`, `[INC0012345]`, `[STD-CONN-01]`, `[inventory.xlsx › Prod PG › row 14]`), groundedness score shown | hidden if nothing was approved or the groundedness check fails ("see the references below") |
| 2 | **Relevant tickets** (Jira, ServiceNow) | key, title, status, resolution excerpt, link; open tickets and stale ones flagged | "No similar past tickets found" |
| 3 | **Relevant how-to documents** (runbooks, procedures, standards) | title, category tag, owner, last updated, link, excerpt | "No how-to document found: consider writing one" |
| 4 | **Relevant spreadsheets** | file › sheet › row, the row as `Column: value`, link or path | "No matching spreadsheet rows" |
| 5 | **Relevant supporting documents** (architecture, postmortems, notes) | title, link, excerpt | "None" |
| 6 | **General outside knowledge** (AI, unverified) | the symptom-only LLM answer, clearly labelled as not from internal records | always shown |

Sections 2–5 are printed verbatim from the records, never rewritten by the LLM. Empty sections stay visible as one line (`cfg.display.show_empty_sections: true`): knowing there is **no** past ticket or **no** runbook is useful during an incident, and a missing runbook is a documentation gap worth reporting. The summary comes first because it is the fastest thing to read; the evidence follows, so every cited ID can be checked.

The config objects make every parameter visible and named in one file. From `config/default.yaml`:

```yaml
search:
  tickets:                       # query_ticket_history → kb_tickets
    search_mode: hybrid          # dense | sparse | hybrid
    alpha: 0.5                   # hybrid weight of dense vs sparse
    context_strategy: chunk      # tickets stay whole: one ticket = one chunk
    fetch_k: 20                  # tickets can be many: fetch wide, narrow later
    filters: {lifecycle: active, ticket_types: [incident, problem, bug]}
  how_to:                        # query_how_to_documents → kb_documents, category in (how_to, standard)
    search_mode: dense
    context_strategy: chunk      # chunk | sentence_window | auto_merge
    window: 2                    # sentence_window: sentences each side
    merge_ratio: 0.5             # auto_merge: merge when more than this share of children match
    merge_levels: 2              # auto_merge: 2 levels (3 was worse in the benchmark)
    fetch_k: 10
    token_budget: 1500
    filters: {lifecycle: active, categories: [how_to, standard]}
  supporting:                    # query_supporting_documents → kb_documents, category = supporting
    search_mode: dense
    context_strategy: chunk
    fetch_k: 10
    token_budget: 1000
    filters: {lifecycle: active, categories: [supporting]}
  spreadsheets:                  # query_spreadsheet_rows → kb_spreadsheets
    search_mode: hybrid          # exact names (cluster IDs, hosts) matter: keep the keyword side
    alpha: 0.4
    fetch_k: 15
    filters: {lifecycle: active}
rerank:
  tickets:      {enabled: true,  model: BAAI/bge-reranker-v2-m3, revision: <pinned>, device: cpu}
  how_to:       {enabled: false, model: BAAI/bge-reranker-v2-m3, revision: <pinned>, device: cpu}
  supporting:   {enabled: true,  model: BAAI/bge-reranker-v2-m3, revision: <pinned>, device: cpu}
  spreadsheets: {enabled: true,  model: BAAI/bge-reranker-v2-m3, revision: <pinned>, device: cpu}
narrow:                          # applied per category after reranking; max_items is a cap, not a quota
  tickets:      {min_score: 0.30, relative_cutoff: 0.5, max_items: 5}
  how_to:       {min_score: 0.30, relative_cutoff: 0.5, max_items: 2}
  supporting:   {min_score: 0.35, relative_cutoff: 0.5, max_items: 3}
  spreadsheets: {min_score: 0.35, relative_cutoff: 0.6, max_items: 3}
triad:
  on_retrieval: false
  on_summary: true
  guidance_sample_rate: 0.1
judges:
  groundedness_local: {provider: local-hhem, model: vectara/hallucination_evaluation_model, threshold: 0.5}
  answer_relevance:   {provider: claude, model: claude-haiku-5-5, prompt_version: v1, threshold: 2}
  context_relevance:  {provider: claude, model: claude-haiku-5-5, prompt_version: v1, threshold: 2}
display:
  show_empty_sections: true
```

**How narrowing works** (`narrow_candidates`): keep items whose reranker score is at least `min_score` **and** at least `relative_cutoff` × the best score in that category, then cap at `max_items`. The relative cut-off adapts the count: one clear match returns one item, several similar tickets return several. Scores are cross-encoder scores (comparable across queries); for a category with reranking off, the thresholds apply to the vector score and are set separately. The starting values above are guesses to be **calibrated with the eval set** (precision and recall per category at each threshold), not tuned by hand.

For a one-off experiment, a config object can be built inline in the entry point so every value shows at the call:

```python
how_to_hits = query_how_to_documents(tenant, symptom, engine=engine,
                                     cfg=SearchConfig(search_mode="hybrid", context_strategy="auto_merge",
                                                      merge_levels=2, fetch_k=10, token_budget=1500,
                                                      filters={"lifecycle": "active", "categories": ["how_to", "standard"]}))
```

### 2c. Ingestion flow (`app/run_ingestion.py`)

```python
def run_ingestion(tenant_id: str, source: str, mode: str, cfg: AppConfig) -> SyncReport:
    tenant = load_tenant(tenant_id, cfg=cfg.tenancy)
    connector = build_connector(source, cfg=cfg.sources[source])        # jira | servicenow | confluence | gdrive | msgraph

    # ── 1. Fetch what is new or changed ───────────────────────────────────────
    if mode == "seed":
        source_docs = connector.seed_full(tenant)
    else:
        cursor = load_cursor(tenant, source)
        source_docs = connector.sync_incremental(tenant, since=cursor)

    # ── 2. Find obsolete and deleted documents ────────────────────────────────
    retired_docs = connector.retire_obsolete(tenant, cfg=cfg.lifecycle)  # kb-obsolete label, [OBSOLETE] prefix, deletes
    if mode == "seed" or cfg.lifecycle.reconcile_ids_nightly:           # on: catches deletes that sent no webhook
        retired_docs += find_deleted_by_reconciliation(tenant, connector, cfg=cfg.lifecycle)

    # ── 3. Normalise and skip unchanged ───────────────────────────────────────
    docs = normalise_documents(source_docs, cfg=cfg.normalise)          # ADF, XHTML, docx, xlsx, Sheets → text + tables, hash
    docs = classify_document_category(docs, cfg=cfg.categories)         # how_to | standard | supporting (rules first)
    changed_docs = skip_unchanged_documents(tenant, docs)               # same content_hash → no re-embedding

    # ── 4. Chunk, embed, store ────────────────────────────────────────────────
    chunks = chunk_documents(changed_docs, cfg=cfg.chunking)            # keeps sentence indexes and parent IDs
    embedded_chunks = embed_chunks(chunks, cfg=cfg.embedding)           # one model per store, cached
    register_sources(tenant, changed_docs, cfg=cfg.store)               # kb_sources: lifecycle, hash, locator
    stored_count = store_chunks(tenant, embedded_chunks, cfg=cfg.store) # each chunk to kb_tickets / kb_documents / kb_spreadsheets by type

    # ── 5. Apply lifecycle and finish ─────────────────────────────────────────
    retired_count = apply_lifecycle(tenant, retired_docs, cfg=cfg.store)  # obsolete → soft delete, deleted → remove
    if cfg.lifecycle.purge_enabled:                                       # on: obsolete chunks kept 90 days for audit
        purge_expired_obsolete(tenant, older_than_days=cfg.lifecycle.retention_days, cfg=cfg.store)

    save_cursor(tenant, source, new_cursor=latest_updated_at(source_docs))
    report = compose_sync_report(source, mode, fetched=len(docs), changed=len(changed_docs),
                                 stored=stored_count, retired=retired_count)
    log_usage(tenant, feature=f"ingest:{source}", steps=collect_step_usage())
    return report
```

### 2d. Follow-ups: conversation, live state through MCP, optional summary

A follow-up is one of four kinds. Explicit commands are the default (predictable, easy to test); letting the LLM pick tools is a designed alternative.

```python
def answer_followup(tenant, followup, history, approved, cfg) -> Reply:
    if followup.kind == "search":                      # /search <text> → steps 2–8 again with new text
        return rerun_retrieval(tenant, followup.text, cfg)

    if followup.kind == "chat":                        # plain question about this incident
        answer = answer_from_history(followup.text, history, cfg=cfg.answer.followup)
        verdict = None
        if should_sample(cfg.triad.followup_sample_rate):          # 10%: LLM judge
            verdict = check_answer_relevance(followup.text, answer.text, cfg=cfg.judges.answer_relevance)
        return compose_reply(answer, verdict=verdict)

    # Live state through MCP, with the tenant's own credentials, read-only tools only
    if followup.kind == "live_ticket":                 # /ticket DBRE-104 or /ticket INC0012345
        live_item = fetch_live_ticket(tenant, ticket_key=followup.arg, cfg=cfg.mcp)   # routes to Atlassian or ServiceNow by key
    elif followup.kind == "live_confluence":           # /confluence STD-CONN-01
        live_item = fetch_live_page(tenant, page_ref=followup.arg, cfg=cfg.mcp.atlassian)
    elif followup.kind == "live_db":                   # /db status <target>
        live_item = fetch_db_health(tenant, target=followup.arg, cfg=cfg.mcp.dbre_toolkit)

    display_live_item(live_item, cfg=cfg.display)      # always show what came back, unchanged
    if not followup.wants_summary:                     # user adds --summary to get an LLM summary
        return compose_reply(live_item)

    summary = summarize_live_item(followup.text, live_item, history, cfg=cfg.answer.live_summary)
    verdict = check_groundedness(summary.text, [live_item], cfg=cfg.judges.groundedness_local)   # every summary
    return compose_reply(summary, verdict=verdict, source=live_item)

    # ALTERNATIVE (off): let the model choose the tool instead of explicit commands
    # answer = answer_with_tools(followup.text, history,
    #                            tools=build_mcp_tools(tenant, servers=["atlassian", "dbre-toolkit"], read_only=True),
    #                            cfg=cfg.answer.tool_calling)
```

Notes:
- `fetch_live_ticket`, `fetch_live_page` and `fetch_db_health` each wrap one MCP tool call (Atlassian `getJiraIssue` or a ServiceNow ticket tool, `getConfluencePage`, our `db_health`), opened with the **tenant's** credentials; the arguments cannot name another tenant. If no ServiceNow MCP server is available to the tenant, our own MCP server exposes a read-only `get_servicenow_ticket` tool over the Table API.
- `/db` reaches only read-only diagnostic tools on our own MCP server (the toolkit functions); no write tool exists.
- Raw live content is always shown as it came back; the LLM summary is optional, labelled, and checked for groundedness against that content.

---

## 3. Sources and tenants

### 3.1 Simulated customers

| | Tenant A | Tenant B |
|---|---|---|
| Atlassian | free Cloud site `acme-dbre.atlassian.net` (Jira + Confluence) | free Cloud site `globex-dbre.atlassian.net` |
| ServiceNow | free personal developer instance (account 1) | personal developer instance (account 2); one instance per account, hibernates when idle: check current terms |
| Google | Drive folder shared with service account `sa-acme` (Docs, Sheets, uploaded `.docx` / `.xlsx`) | folder shared with `sa-globex` |
| Secrets | `dbre-agent/acme/*` in Secrets Manager | `dbre-agent/globex/*` |
| KMS | key `alias/dbre-agent-acme` | key `alias/dbre-agent-globex` |

Two separate Atlassian sites (the free plan allows up to 10 users each) give each tenant its own credentials and data, which is what a real deployment looks like. One site with two projects would be cheaper to set up but would not test credential separation.

**Populating the sources.** `tools/populate_sources.py` writes the existing `seed_data.py` tickets and playbooks into each tenant's Jira and Confluence (and a few Google Docs, Sheets, `.docx` and `.xlsx` files in Drive) through the APIs, with different variants per tenant and one **canary record** per tenant (a unique phrase only that tenant has). "Seeding" then means ingestion from the real sources; `seed_data.py` stays as the fixture that fills them and as the offline test data.

### 3.2 Connector contract (one module per source)

Each source implements the same four functions; the pipeline never calls a source API directly.

```python
# sources/base.py
class SourceConnector(Protocol):
    def fetch(self, tenant: Tenant, since: Cursor | None) -> Iterator[SourceDocument]: ...
    def seed_full(self, tenant: Tenant) -> list[SourceDocument]: ...                      # initial load: fetch(since=None)
    def sync_incremental(self, tenant: Tenant, since: Cursor) -> list[SourceDocument]: ... # fetch(since=cursor - overlap)
    def retire_obsolete(self, tenant: Tenant, cfg: LifecycleConfig) -> list[SourceDocument]: ...  # obsolete markers + hard deletes
```

Connectors only fetch and classify; chunking, embedding, storing and cursor updates happen in `run_ingestion()` (section 2c), so every source goes through the same visible steps. `seed_full` and `sync_incremental` share `fetch` and differ only in the starting cursor. `SourceDocument` is the normalised shape every source produces:

```python
@dataclass
class SourceDocument:
    doc_id: str            # stable: "<tenant>:<source>:<native id>", e.g. "acme:jira:DBRE-104"
    tenant_id: str
    source: Literal["jira", "servicenow", "confluence", "gdrive", "msgraph", "fileshare"]
    content_type: str      # "jira_issue", "snow_incident", "snow_kb_article", "confluence_page", "gdoc", "gsheet", "docx", "xlsx", ...
    category: str          # tickets: ticket type; documents: how_to | standard | supporting (section 3.6)
    title: str
    body_text: str         # converted to plain text / markdown
    tables: list[Table]    # spreadsheets and document tables: sheet name, header, rows (section 3.5)
    url: str
    updated_at: datetime
    content_hash: str      # sha256 of title + body + embedded metadata; unchanged hash = skip re-embedding
    lifecycle: Literal["active", "obsolete", "deleted"]
    metadata: dict         # engine, severity, status, labels, owner, components, ...
```

### 3.3 How each source does "what changed?"

| Source | Full load | Incremental | Body format → text | Deletes |
|---|---|---|---|---|
| Jira Cloud (REST v3) | `POST /rest/api/3/search/jql` with `project = DBRE`, paged by `nextPageToken` | same JQL `AND updated >= "<cursor>"` (minus a 5-minute overlap) | Atlassian Document Format (JSON) → markdown | webhook `jira:issue_deleted`, plus nightly reconciliation of all IDs |
| ServiceNow (Table API) | `GET /api/now/table/{incident,problem,change_request,kb_knowledge}` with `sysparm_query`, paged by `sysparm_offset` | `sys_updated_on>=<cursor>` (minus the overlap) | HTML fields → markdown | `sys_audit_delete` (only for audited tables, and may be restricted to external callers), plus nightly reconciliation |
| Confluence Cloud (REST v2) | `GET /wiki/api/v2/spaces/{id}/pages?body-format=storage` | CQL `lastmodified > "<cursor>"` (v1 search) or the page `version.createdAt` | storage XHTML → markdown | webhook `page_removed` / `page_trashed`, plus reconciliation |
| Google Drive (Drive v3): Docs, Sheets, `.docx`, `.xlsx` | `files.list` in the tenant folder; Docs exported as markdown, Sheets read with the Sheets API, uploaded files downloaded (`files.get?alt=media`) | Drive **Changes API**: `changes.getStartPageToken`, then `changes.list(pageToken)` | per type, section 3.5 | change entry with `removed: true` or `trashed: true` |

Cursors live in `sync_state(tenant_id, source, cursor, last_run_at, last_status)`. The overlap window plus `content_hash` makes re-processing harmless (idempotent upserts).

### 3.4 Obsolete vs deleted vs stale

Three different situations, handled differently:

| State | How it is detected | What happens |
|---|---|---|
| **Obsolete** (still exists at the source, but must not be used) | standard label **`kb-obsolete`** on Jira issues and Confluence pages (queryable: JQL/CQL `labels = kb-obsolete`); Drive files (Docs, Sheets, Word, Excel): file name prefix **`[OBSOLETE]`** or moved to the tenant's `Archive` folder (Drive labels need Google Workspace, so the prefix is the portable rule); spreadsheet rows: `obsolete` in a `status` column | **soft delete**: chunks get `lifecycle = obsolete` and are filtered out of retrieval; kept for audit; purged after `OBSOLETE_RETENTION_DAYS` (default 90) |
| **Deleted** (gone at the source) | webhook / Drive change, or missing in the nightly ID reconciliation | tombstone, chunks removed from the vector store at once |
| **Stale** (active but old) | `last_updated` older than `STALE_AFTER_DAYS` (730), as today | still retrieved, shown with the existing staleness warning |

Why a label and not a name marker for Jira and Confluence: labels are first-class, searchable in one query, and don't change the title people search for. The marker convention is documented for the customer's admins in `docs/source-conventions.md` (to write).

### 3.5 Office files and spreadsheets (Word, Excel, Google Sheets)

Many teams keep runbooks, inventories and on-call notes in Word documents and spreadsheets, where the **file name and a title row** say what is inside (for example `Aurora-failover-checklist.docx`, `DB inventory 2026.xlsx` with a "Production PostgreSQL clusters" title). They come in through the same connector contract, as file types of a Drive source rather than new sources.

**Where the files live**

| Location | Connector | Incremental | Notes |
|---|---|---|---|
| Google Drive (each tenant's folder): Google Docs, **Google Sheets**, uploaded `.docx` / `.xlsx` | `sources/gdrive.py` (replaces `gdoc` with one Drive connector) | Drive Changes API, as for Docs | one connector for every file type in the folder |
| Confluence page attachments (`.docx`, `.xlsx`) | `sources/confluence.py` | attachment `version` / `createdAt` | attachment belongs to its page: same tenant, same lifecycle |
| OneDrive / SharePoint (later, if a target customer uses Microsoft 365) | `sources/msgraph.py` | Microsoft Graph **delta query** (`/drive/root/delta`) | same contract; needs a Microsoft 365 tenant to test |

**Parsing (in `normalise_documents`, one converter per type)**

| Type | Converter | What is kept |
|---|---|---|
| `.docx` | `from_docx()`: `python-docx` (or Microsoft's `markitdown`, to compare) | headings → markdown headings (so heading-aware chunking still works), paragraphs, lists, tables → markdown tables; core properties (title, author, modified) → metadata |
| Google Docs | Drive export as markdown, as before | same as `.docx` |
| `.xlsx` | `from_xlsx()`: `openpyxl` with `data_only=True` (cached formula values, not formulas) | per sheet: sheet name, header row, rows as records; hidden sheets skipped unless `include_hidden_sheets` |
| Google Sheets | `from_gsheet()`: Sheets API `spreadsheets.get` + `values.batchGet` (CSV export only returns the first sheet) | same shape as `.xlsx` |

Rules: never execute macros (`.docm`, `.xlsm` are parsed as data only), cap file size and rows (`max_file_mb`, `max_rows_per_sheet`), and treat every cell and paragraph as untrusted text (a document can contain instructions aimed at the LLM; the prompts mark retrieved text as data).

**Spreadsheets are chunked differently from documents.** Splitting a sheet every 128 tokens mixes rows and loses which value belongs to which column. Three table strategies, chosen per file by config (`ChunkConfig.table_strategy`), all keeping the file name, title and sheet name on every chunk:

| Strategy | Chunk = | Good for |
|---|---|---|
| `row` (default) | one row written as `Column: value` pairs, with the header repeated: `DB inventory 2026 / Production PostgreSQL clusters / row 14: Cluster: orders-pg; Engine: PostgreSQL 16; Owner: team-payments; Replica lag alert: 30 s` | registers and inventories (one fact per row) |
| `table` | a block of up to `max_rows_per_chunk` rows as a markdown table, header included | small tables read as a whole (checklists, contact lists) |
| `sheet_summary` | one chunk per sheet: file name, title, sheet name, headers, row count, first rows | "which file has the failover contacts?"; always added next to `row` or `table` |

Row identity: `doc_id#sheet!<key>` where `<key>` is the value of a configured `key_column` (e.g. cluster name) or, without one, a hash of the row. On a Drive change the whole file is re-parsed, row hashes are compared, and only changed rows are re-embedded; removed rows are deleted. Row-level obsolete: if a sheet has a `status` column, rows with `obsolete` are retired like documents.

**Questions retrieval can't answer well.** "How many clusters are still on PostgreSQL 14?" needs counting over rows, not similar text. Designed but off: load each sheet into a per-tenant DuckDB table at ingestion and route counting/aggregate questions to a read-only text-to-SQL step (`answer_from_table()`, row cap and timeout), behind a flag (`cfg.tables.sql_answers.enabled`, off until there is an eval for it). This is the B19 text-to-SQL item from the scenario drills.

**The file name and title matter more here.** Many of these files have little prose, so the embedded text of every chunk starts with `file name / title / sheet name`, and both are stored as metadata filters (e.g. search only files whose title mentions "inventory").

### 3.6 Collections: where each kind of record is stored

Records are grouped by **the shape of the content**, not by the tool they came from. The usual advice is one collection with a type field until the schema, the chunking or the search behaviour differ; tickets, documents and spreadsheet rows differ on all three, so each gets its own collection, tuned and searched on its own (section 2b), with one shared registry for lifecycle and links.

| Collection | Holds | Unit (chunk) | Answer section |
|---|---|---|---|
| `kb_sources` (no vectors) | one row per ticket, document or file: lifecycle, content hash, updated_at, owner, **locator** (`url`, `path`, `file_name`), category | – | used by all |
| `kb_tickets` | Jira issues; ServiceNow incidents, problems, changes | one ticket, field-aware text | Relevant tickets |
| `kb_documents` | Confluence pages, Google Docs, Word files, ServiceNow knowledge articles, playbooks and standards | heading-aware chunks (128 tokens default) | Relevant how-to documents / Relevant supporting documents (by `category`) |
| `kb_spreadsheets` | Excel and Google Sheets | one row (`Column: value`) or one sheet summary | Relevant spreadsheets |
| `kb_conversations` (later) | Slack / Teams threads | one thread or message window | (later) |

**Common typed columns on every chunk table** (real columns, not JSON, so filters can use indexes): `tenant_id`, `doc_id` (→ `kb_sources`), `chunk_id`, `source_system` (`jira` | `servicenow` | `confluence` | `gdrive` | `msgraph` | `fileshare`), `content_type`, `category`, `title`, `lifecycle`, `updated_at`, `engine_families`, `content`, `embedding`. Anything type-specific goes in a `metadata` JSONB column.

**Tickets from Jira and ServiceNow in one schema** (`kb_tickets`):

| Common field | Jira | ServiceNow |
|---|---|---|
| `ticket_key` | `DBRE-104` | `INC0012345`, `PRB…`, `CHG…` |
| `ticket_type` | issue type (bug, incident, task) | table: `incident`, `problem`, `change_request` |
| `title` | summary | `short_description` |
| `description` | description (ADF → markdown) | `description` |
| `root_cause` | custom field | problem `cause_notes`, incident close notes |
| `resolution` | resolution + resolving comment | `close_notes`, `close_code` |
| `status`, `priority` | status, priority | `state`, `priority` |
| `engine_families`, `ci` | engine field, components | `cmdb_ci` (often the database server itself) |
| `assignment_group` | team / component | `assignment_group` |
| `opened_at`, `resolved_at` | created, resolutiondate | `opened_at`, `resolved_at` |

ServiceNow **knowledge articles** (`kb_knowledge`) are documents and go to `kb_documents`. ServiceNow **work notes** are internal and often sensitive: ingested only with `cfg.sources.servicenow.include_work_notes` (off by default).

**Document categories** (`kb_documents.category`), set at ingestion by `classify_document_category()`:

| Category | Examples | Shown under |
|---|---|---|
| `how_to` | runbooks, procedures, checklists, troubleshooting guides | Relevant how-to documents |
| `standard` | architecture standards, playbooks (v1's `dba_architecture_standards`) | Relevant how-to documents (tagged "standard") |
| `supporting` | architecture and design docs, postmortems, meeting notes, vendor notes | Relevant supporting documents |

Rules first, in this order: a source label or space (Confluence label `runbook` / `standard`, space key), the Drive folder (`/Runbooks`, `/Standards`), title keywords ("runbook", "how to", "procedure", "checklist"), else `supporting`. An LLM classifier is designed but off (`cfg.categories.llm_fallback.enabled`), for tenants whose sources follow no convention; its output is stored with the rule that decided it, so a category can always be explained.

**Locators, so every item can be opened.** `kb_sources` keeps a `url` for everything online and `path` + `file_name` for files on a share. Spreadsheet rows add `sheet` and `row_key`, and their link points at the row where the tool allows it (Google Sheets `…/edit#gid=<sheetId>&range=A14`; Excel on SharePoint/OneDrive: the file `webUrl` plus sheet and row in the citation). A citation then reads `DB inventory 2026.xlsx › Production PostgreSQL › row 14`, with a link.

**Embedded text starts with a header for its type**, a simple form of contextual retrieval that matters most for short rows:
- ticket: `Ticket INC0012345 (ServiceNow incident, PostgreSQL, P2, resolved): <title> …`
- document: `<title> › <section heading> (how-to, Confluence space DBRE): …`
- spreadsheet row: `<file name> / <title> / <sheet>, row 14: Cluster: orders-pg; Engine: PostgreSQL 16; …`

**Tenant isolation per collection.** pgvector/Aurora: each `kb_*` table is **list-partitioned by `tenant_id`** with its own HNSW and GIN indexes per partition, plus row-level security on top. Each tenant's search runs on its own index, so the tenant filter costs no recall (a filter applied after an HNSW scan can return too few rows; pgvector 0.8's iterative scans reduce that but are off by default). Pinecone: one namespace per tenant and collection (`acme__kb_tickets`). Qdrant: tenant payload index or a collection per tenant.

---

## 4. Chunking and embedding (separate, source-independent)

```python
chunks = chunk_documents(docs, cfg: ChunkConfig)     # chunking/strategies.py
vectors = embed_chunks(chunks, cfg: EmbeddingConfig) # embedding/embedder.py
```

**`ChunkConfig`**: `strategy` (`fixed` | `sentence` | `hierarchical`), `chunk_tokens` (128), `overlap_tokens`, `hierarchy_levels` (e.g. 512 → 128), `respect_headings` (split on markdown headings first), and for tables `table_strategy` (`row` | `table` | `sheet_summary`), `max_rows_per_chunk`, `key_column`, `include_header` (section 3.5).

The chunker writes everything the query-time strategies need, so the strategy can change without re-ingesting:
- every sentence gets `(doc_id, sentence_index)`, so **sentence window** can fetch neighbours by index;
- every leaf gets `parent_id` and `level`, so **auto-merging** can replace matched leaves with their parent;
- tickets keep today's field-aware text (key + summary + description + root cause + resolution), so short Jira records stay one chunk.

**`EmbeddingConfig`**: `provider` (gemini), `model` (`gemini-embedding-001`), `dimensions` (768), `task_type`, `batch_size`, `cache` (the existing SQLite cache). The rule from v1 stays: one embedding model per store, never a fallback model (vectors from two models are not comparable). Changing the model means a re-embed into a new collection and a switch-over.

---

## 5. Vector stores (one module per backend, same contract)

The v1 dispatcher contract (`init_store`, `get_store_count`, `store_record`, `search_records`) is kept and extended:

```python
class VectorStore(Protocol):
    def init_store(self, collection: str) -> None: ...
    def upsert_chunks(self, tenant: Tenant, chunks: list[EmbeddedChunk]) -> int: ...
    def delete_doc(self, tenant: Tenant, doc_id: str) -> int: ...
    def set_lifecycle(self, tenant: Tenant, doc_id: str, lifecycle: str) -> int: ...
    def search(self, tenant: Tenant, query_vec, query_text, cfg: SearchConfig) -> list[Hit]: ...
    def get_neighbours(self, tenant: Tenant, doc_id: str, sentence_index: int, window: int) -> list[Chunk]: ...
    def get_parent(self, tenant: Tenant, parent_id: str) -> Chunk | None: ...
    def count(self, tenant: Tenant, collection: str) -> int: ...
```

Every method takes the tenant; there is no call without one. The hit shape stays `{id, title, category, content, metadata, score}`.

| Backend | Tenant isolation | Notes |
|---|---|---|
| pgvector (Docker) / Aurora | list partition per tenant (own HNSW + GIN indexes, section 3.6), `tenant_id` column + **row-level security**: `ALTER TABLE ... ENABLE ROW LEVEL SECURITY; CREATE POLICY tenant_isolation USING (tenant_id = current_setting('app.tenant_id'))`; the app sets `SET app.tenant_id` per connection and connects as a role without `BYPASSRLS` | the database refuses other tenants' rows even if the app has a bug; hybrid search (HNSW + GIN `tsvector`) stays hand-written SQL |
| Pinecone | one namespace per tenant and collection: `acme__kb_tickets` | no cross-namespace queries; API key per project if stricter separation is needed |
| Qdrant (later; third standalone store per the standing requirement) | payload filter on `tenant_id` with the tenant index, or a collection per tenant | runs in Docker; native hybrid (sparse + dense) |

**Encryption.** Content and metadata columns are envelope-encrypted with the tenant's KMS key (a data key per tenant, cached in memory, rotated yearly); vectors stay plaintext because they must be searchable. Note for the security section of the README: embeddings can leak some content (embedding inversion), so the vector store itself is still tenant-isolated and access-controlled, not treated as safe because the text is encrypted.

---

## 6. Retrieval (one function, strategy as a parameter)

```python
hits = query_vector_db(tenant, query, collection=..., engine=..., cfg: SearchConfig)   # retrieval/query.py

# named wrappers used by run_query(), one per answer section (retrieval/categories.py)
query_ticket_history(tenant, query, *, engine, cfg)        # kb_tickets
query_how_to_documents(tenant, query, *, engine, cfg)      # kb_documents, category in (how_to, standard)
query_supporting_documents(tenant, query, *, engine, cfg)  # kb_documents, category = supporting
query_spreadsheet_rows(tenant, query, *, engine, cfg)      # kb_spreadsheets
narrow_candidates(hits, *, cfg: NarrowConfig)              # min_score, relative_cutoff, max_items
```

**`SearchConfig`** (one per category)
- `search_mode`: `dense` | `sparse` | `hybrid` (`alpha`)
- `context_strategy`: `chunk` | `sentence_window` | `auto_merge`
- `window` (sentences each side, for `sentence_window`), `merge_ratio` (0.5) and `levels` (2) for `auto_merge`
- `fetch_k` (how many candidates to fetch before reranking and narrowing; wide for tickets), `token_budget` (cap on context sent to the LLM)
- `filters`: engine family (today's `filter_by_engine`), `lifecycle = active`, source, date range

Steps: search leaves → apply filters → expand (neighbours or parent merge) → dedupe overlapping text → trim to `token_budget` → return hits with the strategy recorded in metadata.

**Candidate funnel per category**: fetch `fetch_k` → rerank (if enabled) → `narrow_candidates` (score floor, relative cut-off, cap) → the gate approves some, all or none. There is no fixed top_k per category: the count follows the evidence (many similar tickets, one standard, no spreadsheet), within the cap.

**Default and evidence.** The `ai-benchmarks/sentence-window-size` study found that at an equal token budget, windows of 1–5 sentences, 128-token chunks and 2-level auto-merging are statistically indistinguishable, single sentences are worse, and 3-level auto-merging is clearly worse under ~600 tokens. So the default is **`chunk` at 128 tokens**, with `sentence_window` and 2-level `auto_merge` as options; the choice is re-made with the eval suite on the real (longer) Jira and Confluence documents, which is where auto-merging helped in the benchmark's "whole answer spans several chunks" cases.

---

## 7. Reranking

```python
ranked = rerank_with_cross_encoder(query, hits, cfg: RerankerConfig)   # rerank/cross_encoder.py
```

`RerankerConfig` (one per category): `model` (`BAAI/bge-reranker-v2-m3`), `revision` (pinned), `device`, `enabled`. Narrowing after the reranker is a separate step (`narrow_candidates`), so the reranker only reorders and scores. Defaults: tickets on (v1 evidence), how-to off (v1 playbooks ranked worse with both tested rerankers; `docs/rerankers-explained.md`), supporting and spreadsheets on until the eval on real documents says otherwise. The reranker score is kept on each hit, logged, and used by the narrowing thresholds.

---

## 8. The gate, the answers and where groundedness applies

The `RelevanceCheck` Pydantic gate stays, extended to the categories: `is_valid_db_issue`, `relevant_ticket_ids`, `relevant_how_to_ids` (at most one `standard`, as v1's `relevant_standard_id`), `relevant_spreadsheet_row_ids`, `relevant_supporting_ids`, and a short `reason`. Each list may be empty. The gate sees the narrowed candidates grouped by category, so its prompt stays short. In LangChain terms it becomes `model.with_structured_output(RelevanceCheck)`; the `triage_golden.json` evals keep their metrics and gain per-category expectations.

**Where can groundedness be checked?** In v1, Section 1 is printed verbatim (nothing generated, so nothing to ground) and Section 2 receives the symptom only (by design, so it has no context to be grounded in). The new flow adds one generated, grounded step:

| Output | Generated from | Groundedness check |
|---|---|---|
| Summary of internal findings (new, shown first) | the gate-approved records of all categories, with citations | **yes, on every answer**, local model |
| Relevant tickets / how-to / spreadsheets / supporting (verbatim) | gate-approved records | not needed (no generation) |
| General outside knowledge (symptom only) | general knowledge | not applicable; answer relevance only |
| General outside knowledge with web search | cited web pages | yes, against the fetched pages (sampled) |
| `/compare <ID>` follow-up | one internal record | yes, on every answer |

**Groundedness with a cheap local model.** A claim-level checker runs after each grounded generation: split the answer into sentences, check each against the cited records, flag unsupported ones. Candidates to compare on the existing triad rows: Vectara's open hallucination model (HHEM, a small cross-encoder), MiniCheck, or a small instruction model through Ollama. The result is attached to the answer ("2 of 7 sentences not supported by the cited records") and logged as LangSmith feedback. If the score is below a threshold, the summary is replaced by "see the references above" rather than shown.

---

## 9. RAG triad: decision

**Recommendation: yes, implement all three as named evaluators, but run each where it adds information.** After the reranker and the gate, an online context-relevance check would mostly repeat what they already decided.

| Metric | Offline (pytest + LangSmith experiments on the golden set) | Online (production) |
|---|---|---|
| `context_relevance` | yes: per category and per item, measures retrieval + rerank + narrowing + gate, per strategy | off by default (`check_context_relevance_per_item` behind `cfg.triad.on_retrieval`): the reranker score, the cut-offs and the gate already filter; log the reranker score instead |
| `groundedness` | yes (LLM judge, to calibrate the local model) | **yes, every grounded answer, local model** (section 8) |
| `answer_relevance` | yes | sampled (e.g. 10%) as a LangSmith online evaluator with an LLM judge |

Each evaluator is its own module with the same signature, so any model or prompt can be swapped and compared:

```python
# evaluation/groundedness.py  (same shape for context_relevance.py and answer_relevance.py)
@dataclass
class JudgeConfig:
    provider: str           # "local-hhem" | "ollama" | "claude" | "gemini"
    model: str
    prompt_version: str     # prompts versioned and stored with results
    threshold: float        # pass/fail decided in code, never by the judge
    effort_or_temperature: str | float | None = None

def check_groundedness(answer: str, contexts: list[Hit], *, cfg: JudgeConfig) -> Verdict: ...   # Verdict(score, reasoning, passed)
# context_relevance.py: check_context_relevance(question, contexts, *, cfg)
# answer_relevance.py:  check_answer_relevance(question, answer, *, cfg)
```

`evaluation/registry.py` maps names (`"groundedness:hhem"`, `"groundedness:claude-haiku"`, ...) to `(check function, config)`, so pytest, LangSmith experiments and the online check all call the same code. `run_rag_triad(question, contexts, answer, metrics=[...])` is a convenience wrapper over the three checks for the offline evals; the entry points call the named checks directly. The prompts and the 0–3 scale come from `ai-benchmarks/rag-triad-judges` (E-022), which already measured judge accuracy and cost per model; its 25 synthetic rows are too easy, so real-document rows are added once ingestion works.

---

## 10. Query flow as a LangGraph graph

The graph wraps the functions from sections 2b–2d, one node per function call, so `run_query()` and the graph show the same steps; the plain `run_query()` stays as the readable version and the CLI default until the graph adds something it can't (persistence across sessions, Studio, deployment).

```
START → detect_engine → [query_ticket_history ∥ query_how_to_documents ∥ query_supporting_documents ∥ query_spreadsheet_rows]
      → rerank + narrow (per category) → gate
gate ── off-topic ──→ reject → END
gate → summarize_approved_records → check_groundedness → compose (sections per category, verbatim)
     → generate_general_guidance (symptom only) → END
follow-ups: same thread (checkpointer); /compare, /search, /sources as graph commands
```

- **State**: tenant, symptom, engine family, hits, gate result, sections, groundedness verdict, cost so far.
- **Runtime context** (not state): tenant identity and permissions, injected per request, the pattern from the Academy email agent. The tenant never comes from the user's text.
- **Checkpointer** replaces `IncidentSession`'s hand-kept history; trimming middleware replaces `MAX_HISTORY_MESSAGES`.
- **Parallel retrieval** of runbooks and playbooks (v1 runs them one after the other).
- **Human-in-the-loop** (`HumanInTheLoopMiddleware` / `interrupt`) is reserved for any future action tool; nothing in this design writes anywhere.
- **Redaction** of hostnames, IPs, keys and emails (today's `redact()`) runs as middleware before any web search and before traces leave the process.

The ingestion job stays plain Python (no LLM, no graph needed). If deployed on LangSmith Deployment it can run as a cron job next to the graph; otherwise a scheduled container.

---

## 11. Where the LangChain family fits (and where it doesn't)

| Piece | Use | Why |
|---|---|---|
| Query orchestration | **LangGraph** `StateGraph` | state, parallel branches, checkpoints, Studio for debugging |
| Model calls | **LangChain** `init_chat_model`, `with_structured_output` | provider swap by config; the Pydantic gate unchanged |
| Middleware | redaction, trimming, (later) HITL | the module-3 patterns |
| Incremental indexing | **compare** our `sync_state` + content hash with LangChain's indexing API (`index()` + `SQLRecordManager`, `cleanup="incremental"`) | worth a short write-up: when the framework's dedupe is enough, when per-tenant cursors and tombstones need our own |
| Tracing | **LangSmith**, with `tenant_id`, `feature`, `strategy` as metadata | per-tenant filtering, cost dashboards |
| Datasets and experiments | **LangSmith**: `triage_golden.json` as a dataset; experiments per retrieval strategy and judge | pytest stays the source of truth in CI |
| Online evaluation | answer relevance (sampled LLM judge); groundedness feedback from the local checker | Monitor section of the exam, and real production practice |
| Alerts | groundedness failure rate, gate rejection spikes, cost per tenant | |
| Deployment | **LangSmith Deployment / Agent Server** (E-018) or a design note if hosting cost matters | |
| Hybrid SQL search, reranker, chunker, connectors, tenant crypto | **our own code** | precise control, already measured, or not covered by the framework |

Data residency: LangSmith cloud stores traces. Traces carry redacted text only, and the tenant's raw documents never go into trace inputs (IDs and scores instead). The README states this trade-off explicitly; self-hosted LangSmith is an Enterprise option.

---

## 12. Where MCP fits

| Use | Direction | Tenant handling |
|---|---|---|
| **Live lookups during an incident**: current status, assignee and latest comments of one Jira ticket or Confluence page | the agent is an MCP **client** of Atlassian's official remote MCP server, through `langchain-mcp-adapters` (`MultiServerMCPClient`, as in Academy module 2) | one MCP connection per tenant, with that tenant's OAuth token; read-only tools only |
| **Our knowledge base as tools for other assistants** (Claude Desktop, Claude Code, other agents): `search_runbooks`, `get_playbook`, `explain_incident`, and the DB diagnostic toolkit functions | our own MCP **server** (planned for Dec 23–24) | the server resolves the tenant from the caller's token, never from a tool argument |
| Google Drive live lookups | optional, same client pattern | per-tenant credentials |
| **Ingestion** | **not MCP** | batch sync needs change feeds, deletes, raw content and its own paging and retries; REST APIs give all four, MCP tools usually don't |

---

## 13. Configuration

One `config.py` with Pydantic settings models (`ChunkConfig`, `EmbeddingConfig`, `RetrievalConfig`, `RerankerConfig`, `JudgeConfig`, `GateConfig`, `TenantConfig`), loaded from `config/default.yaml` and overridable by environment variables. Every run records its full config (and the seed or sync fingerprint) in the eval results and in the trace metadata, so any score can be traced back to the exact settings, as `compare_baseline.py` does today.

---

## 14. Cost and monitoring

- Each model call logs: tenant, feature (`gate`, `summary`, `guidance`, `judge:*`, `embed`), model, input and output tokens, cost (from a price table in config), latency. Written to a `usage` table and attached to the trace.
- Daily report: cost per tenant and feature; the embedding cache hit rate; sync lag per source.
- LangSmith dashboards and alerts on top (section 11).

---

## 15. Tests (what must be proven)

| Test | Kind |
|---|---|
| Tenant A searching B's canary phrase gets zero B records, on every backend; same through the MCP server and the graph | integration, per backend |
| RLS: a connection without `app.tenant_id` sees nothing | integration (pgvector) |
| `sync_incremental` twice with no source change does nothing (idempotent); a changed hash re-embeds only that document | unit, faked connector |
| A Jira issue and a ServiceNow incident map to the same `kb_tickets` fields; work notes excluded unless enabled | unit, fixtures |
| `classify_document_category` puts labelled runbooks, standards and notes in the right category and records the deciding rule | unit |
| `narrow_candidates`: one strong hit returns one item, several close hits return several, nothing above the floor returns none; an empty category shows its "none found" line | unit |
| `kb-obsolete` label → excluded from retrieval; removed label → back; deletion → gone | unit + integration |
| Chunker: neighbour and parent IDs consistent; `auto_merge` never exceeds `token_budget` | unit |
| Gate evals on `triage_golden.json` keep their thresholds | eval (`RUN_EVALS=1`) |
| Triad evaluators: accuracy on the labelled rows per judge config | eval |
| Groundedness checker catches an injected invented ticket ID or command | unit, fixed rows |
| `.docx` headings survive as markdown headings; `.xlsx` rows become `Column: value` chunks with file, title and sheet name; hidden sheets skipped; a macro file is parsed, never run | unit, fixture files |
| Editing one spreadsheet row re-embeds only that row; deleting a row removes its chunk | unit, faked Drive |

The fast unit tests stay network-free (fakes for connectors, stores and models), as in v1.

---

## 16. Proposed layout

```
dbre_agent/
  config.py
  tenancy/      tenants.py, crypto.py (KMS envelope), secrets.py
  sources/      base.py, jira.py, servicenow.py, confluence.py, gdrive.py, msgraph.py (later), convert.py (ADF, XHTML, HTML, docx, xlsx, Sheets)
  ingest/       pipeline.py, sync_state.py, lifecycle.py (obsolete, delete, purge), categories.py (classify_document_category)
  chunking/     strategies.py
  embedding/    embedder.py (cache kept)
  stores/       base.py, pgvector.py, pinecone.py, qdrant.py
  retrieval/    query.py, categories.py (query_ticket_history, ...), narrow.py, sentence_window.py, auto_merge.py, filters.py
  rerank/       cross_encoder.py
  gate/         relevance_check.py
  evaluation/   context_relevance.py, groundedness.py, answer_relevance.py, registry.py, triad.py
  graph/        state.py, nodes.py, build.py
  mcp/          server.py, clients.py
  observability/ usage.py, tracing.py
tools/          populate_sources.py
```

Plus `app/run_query.py` and `app/run_ingestion.py` (section 2a), the two readable entry points.

The v1 modules (`helper/*`, `vectordb_rag_troubleshooting.py`, `seed.py`) are **not moved**; they stay as the reference implementation while each step is rewritten in this layout with its full parameter list. The v1 tests and `triage_golden.json` evals are the check that the rewrite behaves the same (or better, with numbers). v1 files are deleted only once the new flow passes the same evals. Domain-specific parts (engine detection, gate prompt, DBRE fields) stay in `gate/` and `retrieval/filters.py`, so the core pipeline stays domain-neutral.

---

## 17. Build order

1. Layout + config objects + `run_query()` written as the full call list with stub functions (returns fixed data), so the flow runs end to end on day one; then replace stubs one at a time, rewriting from v1, each with a unit test.
2. Tenancy: `tenant_id` everywhere, RLS, Pinecone namespaces, the isolation tests (with seed data, before any real source).
3. Collections (`kb_sources`, `kb_tickets`, `kb_documents`, `kb_spreadsheets`, partitioned by tenant); two free Atlassian sites; `populate_sources.py`; Jira connector (`seed_full`, `sync_incremental`, `retire_obsolete`); then the ServiceNow connector into the same `kb_tickets` schema.
4. Confluence connector (with attachments); then the Google Drive connector (Docs, Sheets, `.docx`, `.xlsx`) with the table chunking strategies.
5. Chunker with sentence and parent indexes; `query_vector_db()` strategies; strategy eval on real documents.
6. LangGraph flow with checkpointer; LangSmith tracing with tenant metadata.
7. Grounded summary + local groundedness checker; triad evaluators ported from `ai-benchmarks`.
8. LangSmith datasets, experiments, online evaluator, alerts; cost report.
9. MCP: Atlassian client tools; our MCP server with tenant-scoped auth.
10. Qdrant backend; KMS envelope encryption; deployment (E-018).

Steps 1–2 fit around the Academy courses; steps 3 onward follow the LCAE exam, as E-023 is planned in the tracker.

---

## 18. Open decisions

1. Summary of internal findings (new grounded summary): add it (enables per-answer groundedness) or keep v1's "verbatim only" rule? This design assumes **add, with citations, and hide it when the check fails**.
2. Obsolete retention: purge after 90 days, or keep tombstones forever for audit?
3. Local groundedness model: HHEM vs MiniCheck vs a small Ollama model, decided by accuracy and latency on the triad rows.
4. Third vector store: Qdrant (current choice) unless target job postings name another.
5. Incremental indexing: own `sync_state`, LangChain `index()`, or both compared.
6. Webhooks need a public endpoint; until deployment, rely on polling plus nightly reconciliation.
7. Follow-up tool choice: explicit commands (`/ticket`, `/confluence`, `/db`, default in this design) or LLM tool-calling (the `ALTERNATIVE (off)` block in 2d), or commands first and tool-calling as an option.
8. Spreadsheet questions that need counting: enable the DuckDB text-to-SQL step (section 3.5) or leave them to retrieval for now.
9. Microsoft 365 (OneDrive / SharePoint via Graph): build the connector now, or only when a target customer needs it.
10. Narrowing thresholds per category (`min_score`, `relative_cutoff`, `max_items`): calibrate on the eval set; start values in section 2b are guesses.
11. Document categories: are rules (labels, spaces, folders, title words) enough for real tenants, or turn on the LLM classifier fallback?
12. ServiceNow work notes: keep excluded by default, or ingest for tenants that allow it?
