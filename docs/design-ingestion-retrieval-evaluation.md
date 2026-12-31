# Design: real-source ingestion, multi-tenant retrieval and evaluation

Status: **draft for review**, 2026-12-08 (updated 2026-12-26: checked answer, ticket resolution and document version checks, section 8a; 2026-12-10: screenshot input, section 12b; storage per record type and LLM-written chunk context, sections 4.1–4.2; 2026-12-09: collections and per-category answers, sections 2b and 3.5; user-set page sizes and /more, section 2b.1). Tracker items: E-023 (real Jira and Confluence), E-015 / E-016 / E-022 (LangSmith tracing, datasets, RAG-triad judges), E-017 (LangGraph flow), E-018 (deployment), plus the standing requirements (real incremental ingestion, two-tenant isolation, cost logging, monitoring).

This repo should show, end to end, how a production RAG agent is built: real sources, incremental sync, tenant isolation, a measured retrieval pipeline, an LLM gate, evaluation that runs offline and in production, and the LangChain stack where it helps. Every component is a plain Python function with a config object, so models and parameters can be swapped without touching the flow, and each choice is backed by an eval rather than a guess.

---

## 1. Goals and non-goals

**Goals**
1. Ingest real Jira, Confluence and Google Docs content for **two simulated customers (tenants)**, first as a full load and then incrementally (changes, obsolete documents, deletes).
2. Keep each tenant's data unreadable by the other at every layer: source credentials, storage, retrieval, traces, MCP tools; prove it with tests.
3. Separate, swappable steps: fetch → normalise → chunk → embed → store → retrieve → rerank → gate → answer → check.
4. Retrieval strategy as a parameter: fixed chunks, sentence window or auto-merging, chosen by evaluation on real documents.
5. The three RAG-triad metrics as separate, named, configurable evaluators, used by pytest, LangSmith experiments and online checks.
6. Groundedness checked on every grounded answer with a cheap local model; LLM judges only offline or sampled.
7. Token usage and cost logged per request, tenant and feature.

**Non-goals (here)**
- Write actions on Jira, Confluence or databases (read-only throughout; actions belong to the later operations agent, E-025).
- Other sources (the connector contract in 3.2 is the extension point).
- A full web application: the browser interface stays a lightweight demo (section 12a).

---

## 2. Architecture at a glance

```mermaid
flowchart LR
  subgraph Sources["Sources (per tenant)"]
    J[Jira Cloud]
    C[Confluence Cloud]
    G[Google Docs]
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
    Q[symptom] --> RT["retrieve per category: tickets, how-to, supporting"] --> RR[rerank + narrow per category] --> GT{RelevanceCheck gate}
    GT -- off-topic --> X[reject]
    GT --> GS[summary of internal findings] --> GC[groundedness check, local model]
    GT --> S1[relevant tickets / how-to / supporting, verbatim]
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
2. **Every tunable is a parameter; values live in one place**, `config/default.yaml`, loaded once as the first line of `main` (file → environment → command line), validated into Pydantic config objects and passed explicitly (`cfg=cfg.rerank`); optional techniques are `enabled: y/n` blocks, and storage settings are checked against the index (section 13.0).
3. **Optional steps are config flags, not commented-out code.** The step stays visible in the entry point as an `if`, with a one-line reason for its default, and tests can run it with the flag on. Commented code is used only for a genuine alternative design, marked `# ALTERNATIVE (off):`.
4. **Steps return data.** Only `display_*` prints; only `ask_*` reads input.
5. **`tenant` is the first parameter** of every function that touches tenant data.
6. **Every step logs** size, latency and cost (one decorator), so the trace mirrors the entry point line by line.
7. **LangGraph comes after**: each graph node calls exactly one of these functions, so the graph wraps the same readable flow (section 10).

### 2b. Query flow (`app/run_query.py`)

Each kind of record has its own retrieval function and its own section in the answer (collections in section 3.5). Every category is searched with a generous `fetch_k`, then narrowed on its own: reranked, cut by score, capped. A category can end up with many items (past tickets), one or two (standards) or none, and the answer says so.

```python
def run_query(tenant_id: str, cfg: AppConfig) -> None:
    tenant = load_tenant(tenant_id, cfg=cfg.tenancy)

    # ── 1. Symptom ────────────────────────────────────────────────────────────
    symptom = ask_symptom(prompt="Describe the database symptom: ", max_chars=cfg.app.max_symptom_chars)
    engine = detect_engine(symptom, families=cfg.retrieval.engine_families)     # None if 0 or 2+ engines named

    # ── 2. Retrieve: one function per category, each with its own fetch_k ────
    ticket_hits      = query_ticket_history(tenant, symptom, engine=engine, cfg=cfg.search.tickets)          # kb_tickets: Jira
    how_to_hits      = query_how_to_documents(tenant, symptom, engine=engine, cfg=cfg.search.how_to)         # kb_documents: runbooks, procedures, standards
    supporting_hits  = query_supporting_documents(tenant, symptom, engine=engine, cfg=cfg.search.supporting) # kb_documents: architecture, postmortems, notes

    # ── 3. Rerank each category ───────────────────────────────────────────────
    if cfg.rerank.tickets.enabled:        # on: ranks the right ticket first in every golden case
        ticket_hits = rerank_with_cross_encoder(symptom, ticket_hits, cfg=cfg.rerank.tickets)
    if cfg.rerank.how_to.enabled:         # off: v1 playbooks ranked worse with both tested rerankers; re-test on real docs
        how_to_hits = rerank_with_cross_encoder(symptom, how_to_hits, cfg=cfg.rerank.how_to)
    if cfg.rerank.supporting.enabled:     # on until an eval says otherwise
        supporting_hits = rerank_with_cross_encoder(symptom, supporting_hits, cfg=cfg.rerank.supporting)

    # ── 4. Narrow each category: score floor, relative cut-off, cap (can be 0) ─
    #       kept → gate and summary; reserve → ranked extras for "/more" (section 2b.1)
    ticket_hits, ticket_reserve           = narrow_candidates(ticket_hits, cfg=cfg.narrow.tickets)
    how_to_hits, how_to_reserve           = narrow_candidates(how_to_hits, cfg=cfg.narrow.how_to)
    supporting_hits, supporting_reserve   = narrow_candidates(supporting_hits, cfg=cfg.narrow.supporting)
    reserves = Reserves(tickets=ticket_reserve, how_to=how_to_reserve, supporting=supporting_reserve)

    # ── 5. Context relevance per item (RAG triad, retrieval side) ─────────────
    if cfg.triad.on_retrieval:            # off: the reranker, the cut-offs and the gate already judge relevance
        retrieval_verdicts = check_context_relevance_per_item(
            symptom, ticket_hits + how_to_hits + supporting_hits,
            cfg=cfg.judges.context_relevance)
        log_verdicts(tenant, retrieval_verdicts, step="retrieval")

    # ── 6. Relevance gate: valid DB issue? which items in each category? ──────
    gate = check_relevance_gate(symptom, tickets=ticket_hits, how_to=how_to_hits,
                                supporting=supporting_hits, cfg=cfg.gate)
    if not gate.is_valid_db_issue:
        display_rejection(gate)
        return
    approved = select_approved_records(gate, tickets=ticket_hits, how_to=how_to_hits,
                                       supporting=supporting_hits)  # ApprovedRecords, per category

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

    # ── 9. Compose and show, one section per category, first page only ───────
    display_limits = resolve_display_limits(cfg.display, cli_overrides=cfg.cli.display)   # YAML → CLI flags → /show
    pages = paginate_sections(approved, reserves, limits=display_limits)                  # what is shown now, what is left
    response = compose_answer(pages=pages, summary=summary, summary_verdict=summary_verdict,
                              guidance=guidance, guidance_verdict=guidance_verdict, cfg=cfg.display)
    display_response(response, cfg=cfg.display)
    if cfg.display.ask_before_more and pages.has_more():   # off: one prompt per section slows an incident; use /more
        pages = offer_more_items(pages, prompt="Show more relevant {section}? [y/N] ", cfg=cfg.display)
    log_usage(tenant, feature="query", steps=collect_step_usage())

    # ── 10. Follow-up loop (section 2d) ───────────────────────────────────────
    session = start_session(symptom, response, pages, max_messages=cfg.conversation.max_messages)
    while True:
        followup = ask_followup(prompt="Follow-up (/more, /show, /help, exit): ")
        if followup.kind == "exit":
            break
        reply, session = answer_followup(tenant, followup, session, cfg)
        display_response(reply, cfg=cfg.display)
```

The three `query_*` functions are thin, named wrappers over one shared `query_vector_db()` (section 6): each fixes its collection and category filter, so the entry point says what is being searched while the search code exists once.

**What the engineer sees** (`compose_answer`, in this order):

| # | Section | Content | Empty case |
|---|---|---|---|
| 1 | **Summary of internal findings** | grounded summary with citations (`[DBRE-104]`, `[STD-CONN-01]`), groundedness score shown | hidden if nothing was approved or the groundedness check fails ("see the references below") |
| 2 | **Relevant tickets** (Jira) | key, title, status, resolution excerpt, link; open tickets and stale ones flagged; ends with "+4 more related tickets: `/more tickets`" when there are more | "No similar past tickets found" |
| 3 | **Relevant how-to documents** (runbooks, procedures, standards) | title, category tag, owner, last updated, link, excerpt | "No how-to document found: consider writing one" |
| 4 | **Relevant supporting documents** (architecture, postmortems, notes) | title, link, excerpt | "None" |
| 5 | **General outside knowledge** (AI, unverified) | the symptom-only LLM answer, clearly labelled as not from internal records | always shown |

Sections 2–4 are printed verbatim from the records, never rewritten by the LLM. Empty sections stay visible as one line (`cfg.display.show_empty_sections: true`): knowing there is **no** past ticket or **no** runbook is useful during an incident, and a missing runbook is a documentation gap worth reporting. The summary comes first because it is the fastest thing to read; the evidence follows, so every cited ID can be checked.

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
rerank:
  tickets:      {enabled: true,  model: BAAI/bge-reranker-v2-m3, revision: <pinned>, device: cpu}
  how_to:       {enabled: false, model: BAAI/bge-reranker-v2-m3, revision: <pinned>, device: cpu}
  supporting:   {enabled: true,  model: BAAI/bge-reranker-v2-m3, revision: <pinned>, device: cpu}
narrow:                          # per category after reranking; max_items is a cap, not a quota
  tickets:      {min_score: 0.30, relative_cutoff: 0.5, max_items: 5, reserve_max: 15}
  how_to:       {min_score: 0.30, relative_cutoff: 0.5, max_items: 2, reserve_max: 5}
  supporting:   {min_score: 0.35, relative_cutoff: 0.5, max_items: 3, reserve_max: 5}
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
  page_size:                     # how many items each section shows at once (user-adjustable, 2b.1)
    tickets: 3
    how_to: 2
    supporting: 2
  ask_before_more: false         # true: prompt "Show more relevant tickets? [y/N]" after the answer
  gate_on_more: true             # reserve items go through the gate before they are shown
  regenerate_summary_on_more: false   # true: the summary is rebuilt to include newly shown items
```

**How narrowing works** (`narrow_candidates`): keep items whose reranker score is at least `min_score` **and** at least `relative_cutoff` × the best score in that category, then cap at `max_items`. The relative cut-off adapts the count: one clear match returns one item, several similar tickets return several. Scores are cross-encoder scores (comparable across queries); for a category with reranking off, the thresholds apply to the vector score and are set separately. The starting values above are guesses to be **calibrated with the eval set** (precision and recall per category at each threshold), not tuned by hand.

For a one-off experiment, a config object can be built inline in the entry point so every value shows at the call:

```python
how_to_hits = query_how_to_documents(tenant, symptom, engine=engine,
                                     cfg=SearchConfig(search_mode="hybrid", context_strategy="auto_merge",
                                                      merge_levels=2, fetch_k=10, token_budget=1500,
                                                      filters={"lifecycle": "active", "categories": ["how_to", "standard"]}))
```

### 2b.1 How many items are shown, and showing more

Three numbers, kept separate because they answer different questions:

| Setting | Question it answers | Default (tickets) | Who changes it |
|---|---|---|---|
| `narrow.max_items` | how many candidates are good enough to send to the gate and the summary | 5 | the eval (quality and cost) |
| `narrow.reserve_max` | how many more ranked candidates (above `min_score`) to keep for "show more" | 15 | config |
| `display.page_size` | how many the engineer sees at once in each section | 3 | **the user** |

**The user controls the page size at three levels**, each overriding the one before:
1. `config/default.yaml` (`display.page_size`): the team default.
2. CLI flags for one run: `--show tickets=5,how_to=3` (or `--show-all 5`).
3. During the session: `/show tickets 8` changes it for the rest of the conversation and redisplays that section.

**Showing more.** Each section with more items ends with a hint line, for example `+4 more related tickets: /more tickets`. The commands:
- `/more tickets` (or `/more how_to`, `/more supporting`) shows the next page of that section;
- `/more` shows the next page of every section that has more;
- the hint disappears when a section is exhausted ("no more related tickets").

Where the next items come from: first the gate-approved items beyond the page size, then the **reserve** (ranked candidates that passed the score floor but not the cap). Reserve items have not been through the gate, so with `display.gate_on_more: true` (default) they are checked in one small gate call before they are shown; with it off they are shown marked "not checked". Nothing is fetched again from the store, so `/more` is fast and the order is stable. If a user asks for more than the reserve holds, `/more tickets --search` runs a wider search for that category only (larger `fetch_k`, excluding what was already shown).

**Prompt or hint?** An interactive prompt after the answer ("Show more relevant tickets? [y/N]", `display.ask_before_more`) is designed but **off by default**: during an incident a question per section slows the engineer down, while a hint line costs nothing and `/more` is always available. Teams that prefer the prompt switch it on.

**The summary and "show more".** The summary of internal findings is built from the approved items at answer time. Newly shown items are listed but don't change the summary unless `display.regenerate_summary_on_more` is on or the user types `/summary`, which rebuilds it from everything shown so far (and re-runs the groundedness check).

Paging state (what each section has shown, what remains) lives in the session (`IncidentSession` in the CLI, the checkpointed graph state in LangGraph), so it survives follow-up questions.

### 2c. Ingestion flow (`app/run_ingestion.py`)

```python
def run_ingestion(tenant_id: str, source: str, mode: str, cfg: AppConfig) -> SyncReport:
    tenant = load_tenant(tenant_id, cfg=cfg.tenancy)
    connector = build_connector(source, cfg=cfg.sources[source])        # jira | confluence | gdoc

    # ── 1. Fetch what is new or changed ───────────────────────────────────────
    if mode == "seed":
        source_docs = connector.seed_full(tenant)
    else:
        cursor = load_cursor(tenant, source)
        source_docs = connector.sync_incremental(tenant, since=cursor)

    # ── 2. Find obsolete and deleted documents ────────────────────────────────
    retired_docs = connector.retire_obsolete(tenant, cfg=cfg.lifecycle)  # sketch; as built: obsolete comes from the label on fetched records, deletes from list_ids() (3.3)
    if mode == "seed" or cfg.lifecycle.reconcile_ids_nightly:           # on: catches deletes that sent no webhook
        retired_docs += find_deleted_by_reconciliation(tenant, connector, cfg=cfg.lifecycle)

    # ── 3. Normalise and skip unchanged ───────────────────────────────────────
    docs = normalise_documents(source_docs, cfg=cfg.normalise)          # ADF / XHTML → markdown, content hash
    docs = classify_document_category(docs, cfg=cfg.categories)         # how_to | standard | supporting (rules first)
    changed_docs = skip_unchanged_documents(tenant, docs)               # same content_hash → no re-embedding

    # ── 4. Chunk, embed, store ────────────────────────────────────────────────
    chunks = chunk_documents(changed_docs, cfg=cfg.chunking)            # keeps sentence indexes and parent IDs
    if cfg.enrichment.enabled:                                          # off until the eval shows a gain (section 4.2)
        chunks = write_chunk_context(chunks, changed_docs, cfg=cfg.enrichment)   # LLM-written context, open-weight model by default
    embedded_chunks = embed_chunks(chunks, cfg=cfg.embedding)           # one model per store, cached
    register_sources(tenant, changed_docs, cfg=cfg.store)               # kb_sources: lifecycle, hash, locator
    stored_count = store_chunks(tenant, embedded_chunks, cfg=cfg.store) # each chunk to kb_tickets or kb_documents by type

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
def answer_followup(tenant, followup, session, cfg) -> tuple[Reply, IncidentSession]:
    if followup.kind == "more":                        # /more [section] [--search] → next page (section 2b.1)
        page, session = show_next_page(tenant, session, section=followup.arg,
                                       widen_search=followup.wants_search, cfg=cfg.display)
        return compose_page_reply(page), session
    if followup.kind == "show":                        # /show tickets 8 → new page size, redisplay that section
        session = set_page_size(session, section=followup.arg, size=followup.number)
        return compose_page_reply(current_page(session, section=followup.arg)), session
    if followup.kind == "summary":                     # /summary → rebuild from everything shown so far
        return rebuild_summary(tenant, session, cfg=cfg.answer.grounded_summary), session
    if followup.kind == "search":                      # /search <text> → steps 2–9 again with new text
        return rerun_retrieval(tenant, followup.text, session, cfg)

    history = session.history
    approved = session.approved

    if followup.kind == "chat":                        # plain question about this incident
        answer = answer_from_history(followup.text, history, cfg=cfg.answer.followup)
        verdict = None
        if should_sample(cfg.triad.followup_sample_rate):          # 10%: LLM judge
            verdict = check_answer_relevance(followup.text, answer.text, cfg=cfg.judges.answer_relevance)
        return compose_reply(answer, verdict=verdict)

    # Live state through MCP, with the tenant's own credentials, read-only tools only
    if followup.kind == "live_ticket":                 # /ticket DBRE-104
        live_item = fetch_live_ticket(tenant, ticket_key=followup.arg, cfg=cfg.mcp.atlassian)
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
- `fetch_live_ticket`, `fetch_live_page` and `fetch_db_health` each wrap one MCP tool call (Atlassian `getJiraIssue` and `getConfluencePage`, our `db_health`), opened with the **tenant's** credentials; the arguments cannot name another tenant.
- `/db` reaches only read-only diagnostic tools on our own MCP server (the toolkit functions); no write tool exists.
- Raw live content is always shown as it came back; the LLM summary is optional, labelled, and checked for groundedness against that content.
- Every branch returns `(reply, session)`; the session carries the history, the approved items and the paging state, so `/more` and `/show` work at any point in the conversation (the remaining `return compose_reply(...)` lines above are shortened for reading).

---

## 3. Sources and tenants

### 3.1 Simulated customers

| | Tenant A | Tenant B |
|---|---|---|
| Atlassian | free Cloud site `acme-dbre.atlassian.net` (Jira + Confluence) | free Cloud site `globex-dbre.atlassian.net` |
| Google | Drive folder shared with service account `sa-acme` (Google Docs) | folder shared with `sa-globex` |
| Secrets | `dbre-agent/acme/*` in Secrets Manager | `dbre-agent/globex/*` |
| KMS | key `alias/dbre-agent-acme` | key `alias/dbre-agent-globex` |

Two separate Atlassian sites (the free plan allows up to 10 users each) give each tenant its own credentials and data, which is what a real deployment looks like. One site with two projects would be cheaper to set up but would not test credential separation.

**Populating the sources.** `tools/populate_sources.py` writes the existing `seed_data.py` tickets and playbooks into each tenant's Jira and Confluence (and a few Google Docs) through the APIs, with different variants per tenant and one **canary record** per tenant (a unique phrase only that tenant has). "Seeding" then means ingestion from the real sources; `seed_data.py` stays as the fixture that fills them and as the offline test data.

### 3.2 Connector contract (one module per source)

Each source implements the same four functions; the pipeline never calls a source API directly.

```python
# sources/base.py
class SourceConnector(Protocol):
    def fetch(self, tenant: Tenant, since: Cursor | None) -> Iterator[SourceDocument]: ...
    def seed_full(self, tenant: Tenant) -> list[SourceDocument]: ...                      # initial load: fetch(since=None)
    def sync_incremental(self, tenant: Tenant, since: Cursor) -> list[SourceDocument]: ... # fetch(since=cursor - overlap)
    def list_ids(self, tenant: Tenant) -> set[str]: ...  # as built; the sketch had retire_obsolete(): obsolete markers + hard deletes
```

Connectors only fetch and classify; chunking, embedding, storing and cursor updates happen in `run_ingestion()` (section 2c), so every source goes through the same visible steps. `seed_full` and `sync_incremental` share `fetch` and differ only in the starting cursor. `SourceDocument` is the normalised shape every source produces:

```python
@dataclass
class SourceDocument:
    doc_id: str            # stable: "<tenant>:<source>:<native id>", e.g. "acme:jira:DBRE-104"
    tenant_id: str
    source: Literal["jira", "confluence", "gdoc"]
    content_type: str      # "jira_issue", "confluence_page", "gdoc"
    category: str          # tickets: issue type; documents: how_to | standard | supporting (section 3.5)
    title: str
    body_text: str         # converted to plain text / markdown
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
| Confluence Cloud (REST v2) | `GET /wiki/api/v2/spaces/{id}/pages?body-format=storage` | CQL `lastmodified > "<cursor>"` (v1 search) or the page `version.createdAt` | storage XHTML → markdown | webhook `page_removed` / `page_trashed`, plus reconciliation |
| Google Docs (Drive v3) | `files.list` in the tenant folder, `files.export` as markdown | Drive **Changes API**: `changes.getStartPageToken`, then `changes.list(pageToken)` | export already text | change entry with `removed: true` or `trashed: true` |

Cursors live in `sync_state(tenant_id, source, cursor, last_run_at, last_status)`. The overlap window plus `content_hash` makes re-processing harmless (idempotent upserts).

**As built for Jira and Confluence (2026-12-29, build tracker A6, A6c, A7).** Where the build differs from the table above:
- **Cursor:** `sync_state(tenant_id, source, scope, cursor, updated_at)`, one row per tenant, source and project or space (`store.sync_state_table`). The cursor is the newest `updated_at` seen and moves only after every changed record is stored, and never back. Without a cursor, or with `--full`, the run is a full load.
- **Overlap:** `ingestion.sync_overlap_minutes`, default 15 (not 5): JQL has minute precision, and the content hash skips what has not changed.
- **Jira time zone:** JQL reads dates in the time zone of the token owner's profile, so the connector reads it once from `/rest/api/3/myself` and converts the cursor. Without this an account that is not on UTC would silently miss hours of changes.
- **Confluence:** the page list is read in full and filtered by `version.createdAt`, so no change is missed; sorting by modified date and stopping early is a later optimisation. CQL is not used.
- **Deletes:** each connector has `list_ids()` (keys or page ids, no bodies). Ingestion compares them with `kb_sources`: on a full load, and on any run with `--reconcile` (meant for a nightly job), a stored record missing at the source has its chunks removed at once and keeps a `deleted` tombstone row in `kb_sources`. Webhooks are not built. The check stops with an error instead of deleting when the source listed nothing, or when more than `ingestion.max_delete_fraction` (0.5) of the stored records would go: a lost permission or an API error looks exactly like a mass delete.
- **One sync at a time:** a Postgres session advisory lock per tenant, source and project or space. A second run that starts meanwhile does nothing and reports `locked`; the database releases the lock if the process dies. It needs a direct connection, not a transaction-pooling proxy.

### 3.4 Obsolete vs deleted vs stale

Three different situations, handled differently:

| State | How it is detected | What happens |
|---|---|---|
| **Obsolete** (still exists at the source, but must not be used) | standard label **`kb-obsolete`** on Jira issues and Confluence pages (queryable: JQL/CQL `labels = kb-obsolete`); Google Docs: title prefix **`[OBSOLETE]`** or moved to the tenant's `Archive` folder (Drive labels need Google Workspace, so the prefix is the portable rule) | **soft delete**: chunks get `lifecycle = obsolete` and are filtered out of retrieval; kept for audit; purged after `OBSOLETE_RETENTION_DAYS` (default 90) |
| **Deleted** (gone at the source) | webhook / Drive change, or missing in the nightly ID reconciliation | tombstone, chunks removed from the vector store at once |
| **Stale** (active but old) | `last_updated` older than `STALE_AFTER_DAYS` (730), as today | still retrieved, shown with the existing staleness warning |

**As built (2026-12-29, build tracker A7).** The `kb-obsolete` label (`ingestion.obsolete_label`) is read from the labels of each fetched record, so no extra API call is needed (a label change moves `updated`, so the incremental sync sees it). The record is stored with lifecycle `obsolete` (column, `kb_sources` and `metadata.lifecycle`) and every search mode filters it out (`metadata->>'lifecycle'`, so tables that predate ingestion need no new column). Removing the label changes the record's hash, so the next sync stores it as active again. `retire_obsolete()` was dropped from the connector contract; `list_ids()` replaces it for deletes (3.3). The `[OBSOLETE]` title prefix for Google Docs and the purge after `OBSOLETE_RETENTION_DAYS` are not built.

Why a label and not a name marker for Jira and Confluence: labels are first-class, searchable in one query, and don't change the title people search for. The marker convention is documented for the customer's admins in `docs/source-conventions.md` (to write).

### 3.5 Collections: where each kind of record is stored

Records are grouped by **the shape of the content**, not by the tool they came from. The usual advice is one collection with a type field until the schema, the chunking or the search behaviour differ; tickets and documents differ on all three, so each gets its own collection, tuned and searched on its own (section 2b), with one shared registry for lifecycle and links.

| Collection | Holds | Unit (chunk) | Answer section |
|---|---|---|---|
| `kb_sources` (no vectors) | one row per ticket, document or file: lifecycle, content hash, updated_at, owner, **locator** (`url`, `path`, `file_name`), category | – | used by all |
| `kb_tickets` | Jira issues | one ticket, field-aware text | Relevant tickets |
| `kb_documents` | Confluence pages, Google Docs, playbooks and standards | heading-aware chunks (128 tokens default) | Relevant how-to documents / Relevant supporting documents (by `category`) |

**Common typed columns on every chunk table** (real columns, not JSON, so filters can use indexes): `tenant_id`, `doc_id` (→ `kb_sources`), `chunk_id`, `source_system` (`jira` | `confluence` | `gdoc`), `content_type`, `category`, `title`, `lifecycle`, `updated_at`, `engine_families`, `content`, `embedding`. Anything type-specific goes in a `metadata` JSONB column.

**Ticket fields** (`kb_tickets`): `ticket_key`, `ticket_type`, `title`, `description` (ADF → markdown), `root_cause`, `resolution`, `status`, `priority`, `engine_families`, `components`, `assignee_team`, `opened_at`, `resolved_at`; comments stay in metadata and are shown, not embedded (as in v1). The schema is source-neutral, so another ticket system maps onto the same fields through its own connector.

**Document categories** (`kb_documents.category`), set at ingestion by `classify_document_category()`:

| Category | Examples | Shown under |
|---|---|---|
| `how_to` | runbooks, procedures, checklists, troubleshooting guides | Relevant how-to documents |
| `standard` | architecture standards, playbooks (v1's `dba_architecture_standards`) | Relevant how-to documents (tagged "standard") |
| `supporting` | architecture and design docs, postmortems, meeting notes, vendor notes | Relevant supporting documents |

Rules first, in this order: a source label or space (Confluence label `runbook` / `standard`, space key), the Drive folder (`/Runbooks`, `/Standards`), title keywords ("runbook", "how to", "procedure", "checklist"), else `supporting`. The deciding rule is stored with the category, so it can always be explained.

**Locators, so every item can be opened.** `kb_sources` keeps the `url` of every ticket and document, and citations link to it.

**Embedded text starts with a header for its type**, a simple form of contextual retrieval:
- ticket: `Ticket DBRE-104 (Jira incident, PostgreSQL, P2, resolved): <title> …`
- document: `<title> › <section heading> (how-to, Confluence space DBRE): …`

**As built (2026-12-30, build tracker A9):** row-level security plus a `tenant_id` filter on every query, a role `dbre_app` that connections `SET ROLE` into, `kb_sources` keyed `(tenant_id, doc_id)`, Pinecone namespaces `<tenant>__<table>`; list partitions per tenant are not built. See CLAUDE.md, "Tenant isolation".

**Tenant isolation per collection.** pgvector/Aurora: each `kb_*` table is **list-partitioned by `tenant_id`** with its own HNSW and GIN indexes per partition, plus row-level security on top. Each tenant's search runs on its own index, so the tenant filter costs no recall (a filter applied after an HNSW scan can return too few rows; pgvector 0.8's iterative scans reduce that but are off by default). Pinecone: one namespace per tenant and collection (`acme__kb_tickets`). Qdrant: tenant payload index or a collection per tenant.

---

### 3.6 Customer variation: mapping, discovery and messy content

The structured setup (an Incident work type with Severity, Engine, Root cause and Resolution fields, runbooks labelled `runbook`) is the best case. Real customers have their own workflows, field names and page trees, often with everything in one long description and the fix buried in a comment. Ingestion must work with what they have, so nothing about a customer's structure is hard-coded.

**1. A per-tenant source mapping (config, not code).**

| Our concept | What customers have | Mapping options |
|---|---|---|
| Which tickets | an incident project, or incidents mixed with other work | projects + work types, or any JQL filter |
| Finished | custom workflows and status names | Jira's **status category** `Done` (exists in every workflow); optional extra status names |
| Severity | Priority, a custom field, or nothing | field ID, `priority`, or none |
| Engine | rarely a field | field ID, or inferred from the text (`detect_engine_family()`) |
| Root cause, resolution | custom fields, or only description and comments | field IDs, or `description + comments` |
| Runbooks | a dedicated space, a page tree, labels, or a title pattern | CQL include rules (`space`, `ancestor`, `label`, `title ~`) and exclude rules (`Template - *`, archived) |

Custom field IDs differ on every site (`customfield_100xx`), so they are only ever read from this mapping.

**2. Discovery at onboarding.** `tools/discover_sources.py` lists the tenant's projects, work types, fields (with dropdown options), statuses and categories, Confluence spaces and page trees, plus a few sample tickets and pages (`GET /rest/api/3/issue/createmeta/...`, `/wiki/api/v2/spaces`), and writes a proposed mapping file. The customer's admin confirms or edits it; nothing is ingested before that.

**3. LLM normalisation for unstructured records.** When a mapped field is missing or empty, one cheap model call per changed record extracts a normalised record from the raw text and comments: `symptom`, `root_cause`, `resolution`, `engine`, `severity`, each marked as extracted or `not stated`, never guessed. The raw text and the source link are kept next to it, Section 1 shows the raw source verbatim as today, and extraction runs only when `content_hash` changes, so the cost is per change, not per question. Structured fields, when present, always win over extracted ones.

**Proof:** the same incident written twice, once structured (fields filled) and once unstructured (a plain Task, everything in one description, the fix in a comment), plus one runbook page with no labels under a "Runbooks" parent page. Both tickets must be found by the same differently-worded questions, with the same engine and finished status (section 15).

## 4. Chunking and embedding (separate, source-independent)

```python
chunks = chunk_documents(docs, cfg: ChunkConfig)     # chunking/strategies.py
vectors = embed_chunks(chunks, cfg: EmbeddingConfig) # embedding/embedder.py
```

**`ChunkConfig`**: `strategy` (`fixed` | `sentence` | `hierarchical`), `chunk_tokens` (128), `overlap_tokens`, `hierarchy_levels` (e.g. 512 → 128), `respect_headings` (split on markdown headings first), `keep_code_blocks` and `keep_tables` (never split a code block or a table across chunks).

The chunker writes everything the query-time strategies need, so the strategy can change without re-ingesting:
- every sentence gets `(doc_id, sentence_index)`, so **sentence window** can fetch neighbours by index;
- every leaf gets `parent_id` and `level`, so **auto-merging** can replace matched leaves with their parent;
- tickets keep today's field-aware text (key + summary + description + root cause + resolution), so short Jira records stay one chunk.

**`EmbeddingConfig`**: `provider` (gemini), `model` (`gemini-embedding-001`), `dimensions` (768), `task_type`, `batch_size`, `cache` (the existing SQLite cache). The rule from v1 stays: one embedding model per store, never a fallback model (vectors from two models are not comparable). Changing the model means a re-embed into a new collection and a switch-over.

### 4.1 How each record type is stored

| Record | Collection | Unit that is searched (embedded) | Unit that is sent to the LLM | Not embedded (metadata, shown in the answer) |
|---|---|---|---|---|
| **Jira ticket** | `kb_tickets` | **the whole ticket as one chunk**: header + summary + description + root cause + resolution (field-aware text, as in v1); a ticket longer than about 1,000 tokens (long descriptions or pasted logs) is split at its fields, never mid-field, with the header repeated on each part | the whole ticket | status, priority, dates, engine, components, link (**comments are embedded**, see "Comments hold the fix" below; they are also shown in the references) |
| **Confluence page** (runbook, standard, design doc) | `kb_documents` | **128-token leaves** inside **512-token parents**, split on headings first (a heading starts a new chunk), with code blocks and tables kept whole; every sentence keeps `(doc_id, sentence_index)` | the matched leaf grown by the retrieval strategy: sentence window, parent (auto-merge) or the leaf itself (`context_strategy`, section 6) | page title, space, labels, owner, last updated, link |
| **Google Doc** | `kb_documents` | as Confluence (exported as markdown) | as Confluence | as Confluence |

Why the difference: a ticket is short and its meaning spans all its fields (symptom, cause, fix), so splitting it into sentences would separate the symptom from the fix; a runbook is long and a question usually targets one step or one section, so small search units find it precisely and the window or parent supplies the surrounding steps ("search small, send bigger").

**Comments hold the fix (decided 2026-12-25).** In real Jira the resolution is often written as a comment, not in a resolution field, so a ticket whose fix is only in its comments would never match a question about that fix. Rules:
- The embedded ticket text becomes: header + summary + description + root cause + resolution field (if any) + **the comments**, in date order, each prefixed with its date and author.
- **Keep all comments** (decided 2026-12-25): no length, bot or status-change filter. Dropping comments risks losing the fix, and the noise is accepted until the evals show it hurts.
- **Long threads:** a ticket still stays one record. If the text passes the ~1,000-token limit above, the split happens at comment boundaries (header repeated on each part), and search results are **grouped by ticket ID** so a ticket appears once. The gate and Section 1 always get the whole ticket.
- The comments are still shown in Section 1 as stored; only what is searched changes.
- Changing the embedded text changes the seed fingerprint: re-seed or re-ingest, re-run the evals and re-baseline (`compare_baseline.py` will report the seed change). Add golden cases whose answer is **only in a comment**, otherwise the effect cannot be measured.
- **TODO (code):** (1) `seed_data.py` and the seed text builder: include comments in `content`; (2) the Jira connector (`sources/jira.py`) already reads comments, so pass them through to the record; (3) `run_ingestion()` (slice 6): comment-boundary split, group-by-ticket in search; (4) add the comment-only golden cases, re-seed every backend (`seed.py --reset`), re-run the evals and update the baselines; (5) update `CLAUDE.md` ("Seed data": comments are no longer metadata-only) in the same commit.

Every chunk is embedded with a **header** (title › section, source, engine; section 3.5), and optionally with an **LLM-written context line** (section 4.2).

**Retrieval eval matrix (before any setting is fixed).** Run on real runbooks with real symptom questions (the duplicate-ticket eval and the paraphrase set), scoring recall@k, MRR, nDCG@10, correctness, the "can't tell" rate and tokens sent, with paired bootstrap intervals:

| Dimension | Values to compare |
|---|---|
| Embedded unit | one sentence · ~128-token leaf of whole sentences · 2–3 sentence groups |
| Context strategy | plain chunk · sentence window · auto-merge · combined ("merge where hits cluster, else window") |
| Window size | 0, 1, 2, 3, 5 sentences each side |
| Auto-merge | merge ratio 0.5 / 0.6; 2 levels (128 → 512) · sections as parents |
| Top-k / fetch_k | 3, 5, 10 / 9, 20 |
| Context per unit | none · title › section header · LLM-written context line (section 4.2) |
| Splitter | default · fixed for numbers, abbreviations, code and log lines |
| Search mode | dense · hybrid (dense + keyword) |
| Reranker | none · cross-encoder · cross-encoder then LLM on the top 3–5 |
| Excerpt order in the prompt | by score · by document position within a document |
| Token budget | 600, 1,200, no limit |

**Open decision: embed sentences or leaves?** One index with **sentences** as the embedded unit and sections as parents serves windows, auto-merging and the combined mode from one set of embeddings (sharper matching, more vectors); **~128-token leaves** give fewer vectors and fuzzier matching. Decided by the matrix above, not in advance.

### 4.2 LLM-written chunk context (contextual retrieval)

A short header helps, but it can't say what a passage *means*: "a small portrait behind glass at the Louvre" never names the Mona Lisa, and "lock queue behind ALTER TABLE" never says "nightly stall". Contextual retrieval asks an LLM, once per chunk at ingestion, to write 50–100 tokens that place the chunk in its document and name what it refers to; that text is prepended before embedding and before keyword indexing. Anthropic reports 49% fewer failed top-20 retrievals with contextual embeddings plus contextual BM25, and 67% with reranking added.

```python
chunks = write_chunk_context(chunks, docs, cfg=cfg.enrichment)   # enrichment/context.py
```

- **Input**: the chunk plus its document (or, for long documents, the section and the page summary). **Output**: a short context line, plus for tickets the symptom phrasings and error strings an engineer might type ("nightly stall", "queries hang at 02:00", `canceling statement due to conflict with recovery`), which is exactly what the paraphrase eval missed.
- **Model**: an **open-weight model run locally** (Ollama or vLLM; e.g. a small Qwen or Llama instruct model) is the default, because this step runs on every chunk at ingestion: no per-token cost, no document text leaves the machine, and it shows the local-model path end to end. A hosted `fast`-tier model (Claude Haiku) is the comparison. Low temperature; a fixed prompt version.
- **Storage**: the generated text goes in its own column (`chunk_context`), with the model name, version and prompt version. It is used **only for finding chunks** (embedding and keyword index); it is **never shown as evidence** and never quoted in Section 1 or cited in the grounded summary, because generated text can be wrong.
- **Cost control**: runs only for new or changed chunks (content hash), cached by `(model, prompt_version, chunk hash)`; re-running with a new model or prompt is a deliberate re-index.
- **Flag**: `cfg.enrichment.enabled`, **off until measured**: the paraphrase eval (question styles, especially indirect and error-message questions) and the golden set run with and without it, with each candidate model; it is switched on only if recall improves without hurting the forbidden-ticket rate.

`EnrichmentConfig`: `enabled`, `model_tier` (`local` | `fast`), `model`, `prompt_version`, `max_context_tokens` (100), `include_symptom_lines` (tickets), `batch_size`, `cache`.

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
| pgvector (Docker) / Aurora | list partition per tenant (own HNSW + GIN indexes, section 3.5), `tenant_id` column + **row-level security**: `ALTER TABLE ... ENABLE ROW LEVEL SECURITY; CREATE POLICY tenant_isolation USING (tenant_id = current_setting('app.tenant_id'))`; the app sets `SET app.tenant_id` per connection and connects as a role without `BYPASSRLS` | the database refuses other tenants' rows even if the app has a bug; hybrid search (HNSW + GIN `tsvector`) stays hand-written SQL |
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
narrow_candidates(hits, *, cfg: NarrowConfig) -> (kept, reserve)   # min_score, relative_cutoff, max_items, reserve_max
```

**`SearchConfig`** (one per category)
- `search_mode`: `dense` | `sparse` | `hybrid` (`alpha`)
- `context_strategy`: `chunk` | `sentence_window` | `auto_merge`
- `window` (sentences each side, for `sentence_window`), `merge_ratio` (0.5) and `levels` (2) for `auto_merge`
- `fetch_k` (how many candidates to fetch before reranking and narrowing; wide for tickets), `token_budget` (cap on context sent to the LLM)
- `filters`: engine family (today's `filter_by_engine`), `lifecycle = active`, source, date range

Steps: search leaves → apply filters → expand (neighbours or parent merge) → dedupe overlapping text → trim to `token_budget` → return hits with the strategy recorded in metadata.

**Candidate funnel per category**: fetch `fetch_k` → rerank (if enabled) → `narrow_candidates` (score floor, relative cut-off, cap) → the gate approves some, all or none. There is no fixed top_k per category: the count follows the evidence (many similar tickets, one standard, no supporting document), within the cap.

**Default and evidence.** The `ai-benchmarks/sentence-window-size` study found that at an equal token budget, windows of 1–5 sentences, 128-token chunks and 2-level auto-merging are statistically indistinguishable, single sentences are worse, and 3-level auto-merging is clearly worse under ~600 tokens. So the default is **`chunk` at 128 tokens**, with `sentence_window` and 2-level `auto_merge` as options; the choice is re-made with the eval suite on the real (longer) Jira and Confluence documents, which is where auto-merging helped in the benchmark's "whole answer spans several chunks" cases.

---

## 7. Reranking

```python
ranked = rerank_with_cross_encoder(query, hits, cfg: RerankerConfig)   # rerank/cross_encoder.py
```

`RerankerConfig` (one per category): `model` (`BAAI/bge-reranker-v2-m3`), `revision` (pinned), `device`, `enabled`. Narrowing after the reranker is a separate step (`narrow_candidates`), so the reranker only reorders and scores. Defaults: tickets on (v1 evidence), how-to off (v1 playbooks ranked worse with both tested rerankers; `docs/rerankers-explained.md`), supporting on until the eval on real documents says otherwise. The reranker score is kept on each hit, logged, and used by the narrowing thresholds.

---

## 8. The gate, the answers and where groundedness applies

The `RelevanceCheck` Pydantic gate stays, extended to the categories: `is_valid_db_issue`, `relevant_ticket_ids`, `relevant_how_to_ids` (at most one `standard`, as v1's `relevant_standard_id`), `relevant_supporting_ids`, and a short `reason`. Each list may be empty. The gate sees the narrowed candidates grouped by category, so its prompt stays short. In LangChain terms it becomes `model.with_structured_output(RelevanceCheck)`; the `triage_golden.json` evals keep their metrics and gain per-category expectations.

**Where can groundedness be checked?** In v1, Section 1 is printed verbatim (nothing generated, so nothing to ground) and Section 2 receives the symptom only (by design, so it has no context to be grounded in). The new flow adds one generated, grounded step:

| Output | Generated from | Groundedness check |
|---|---|---|
| Summary of internal findings (new, shown first) | the gate-approved records of all categories, with citations | **yes, on every answer**, local model |
| Relevant tickets / how-to / supporting (verbatim) | gate-approved records | not needed (no generation) |
| General outside knowledge (symptom only) | general knowledge | not applicable; answer relevance only |
| General outside knowledge with web search | cited web pages | yes, against the fetched pages (sampled) |
| `/compare <ID>` follow-up | one internal record | yes, on every answer |

**Groundedness with a cheap local model.** A claim-level checker runs after each grounded generation: split the answer into sentences, check each against the cited records, flag unsupported ones. Candidates to compare on the existing triad rows: Vectara's open hallucination model (HHEM, a small cross-encoder), MiniCheck, or a small instruction model through Ollama. The result is attached to the answer ("2 of 7 sentences not supported by the cited records") and logged as LangSmith feedback. If the score is below a threshold, the summary is replaced by "see the references above" rather than shown.

### 8a. Checked answer: ticket resolution, document version, addendum (decided 2026-12-26, not built)

The summary of internal findings above is one call over all approved records. This section replaces it with two focused calls, because a ticket and a document need different checks. Everything before an LLM call is plain Python.

1. **Retrieve, narrow, rerank, gate.** Unchanged.
2. **Choose what gets an LLM check.** The top-ranked gate-approved ticket and the approved how-to or standard (at most one each). Every other approved record goes to the addendum (step 7).
3. **Find the database version in Python, after the gate.** `detect_engine_family()` already finds the engine; a new `detect_engine_version(symptom, engine)` finds the version with regular expressions ("MySQL 8.0.35", "8.0", "mysql8", "PG16"). It returns a version, nothing, or "ambiguous" (the symptom names two, for example primary 8.0 and replica 5.7). On nothing or ambiguous the engineer is asked, with "I don't know" as a valid answer. Asking happens after the gate, so an off-topic question or an empty result never gets a version prompt. The version is stored in the graph state of the thread, so follow-ups reuse it; `/version 8.0.36` changes it. In LangGraph the question is an `interrupt()`; the API answers `needs_version: true` and the client resumes with the version. Later, a read-only `SELECT VERSION()` through the MCP diagnostics server (section 12) replaces asking.
3b. **Cluster inventory: version from the cluster the engineer names (A2).** Engineers rarely type a version; they type the name they use for the database, often a CNAME or an A record (`orders-db`, `orders-db.prod.example.com`) instead of the cluster endpoint (`orders.cluster-abc123.us-east-1.rds.amazonaws.com`). A per-customer inventory file lists the clusters: `name` (the inventory's own id), `engine`, optional `version`, `endpoint` (the real cluster endpoint; the diagnostics connect to it), `aliases` (the CNAMEs and A records engineers type instead of the endpoint), `short_name` (the everyday label such as `ordersdb`) and `credentials_ref` (the *name* of a secret in the customer's secret store or an environment variable, never the secret). Python only, no LLM: the symptom is split into host-like tokens (port, trailing dot and case ignored) and each token is compared with those columns; nothing is derived, so a label is matched only when it is listed. A name that two clusters share (the same `short_name` in prod and stage) is ambiguous. Order of precedence: a version the engineer typed in the symptom, then the inventory, then asking. A name that matches two clusters counts as ambiguous and the engineer is asked. When the symptom names no engine but names an inventoried cluster, the inventory supplies the engine. Resolving an unlisted CNAME through DNS and mapping its target to a cluster is a possible later fallback; it needs the agent to run where it can resolve the customer's private names, so it is not part of the first slice. The inventory file is customer data: `config/inventory.yaml` is gitignored, `config/inventory.example.yaml` is committed, and the file is part of the implementation plan (implementation guide, C4).
4. **Ticket check (one LLM call).** Input: the symptom, the version and the ticket with its comments in order. Output (`TicketCheck`): a verdict (`confirmed_fix`, `workaround`, `reopened`, `unresolved`, `unclear`), the problem, the resolution (only for `confirmed_fix`) and the evidence as dated comment quotes. The comments decide, not the status field: a ticket marked Done can have a later "this came back" comment. Only a confirmed fix gets a generated description and resolution summary; any other verdict prints the ticket verbatim with a warning. The Jira link is always the source. The model is the regular low-cost hosted one (the provider setting: Claude Haiku 5.5 or Gemini flash-lite), decided 2026-12-26; a local model for the summary is a later comparison on the same golden cases (E-021), not a requirement. The call also returns **notes for the engineer** about the commands and settings in the resolution (see below).
5. **Document check (one LLM call).** Python checks first: the page's `status`, `last_updated` against `STALE_AFTER_DAYS`, and an `applies_to` version range if ingestion extracted one, compared with the engineer's version in code. The call then gets the symptom, the version and the document and returns a verdict (`valid`, `outdated_for_version`, `unknown`) plus the steps that hold for this version and the steps flagged with the reason (for example `SHOW SLAVE STATUS` became `SHOW REPLICA STATUS` in MySQL 8.0.22). The Confluence link is the source. The call also returns **notes for the engineer**, shown at the bottom of the document part with a closing line asking the engineer to verify the flagged items before running them (see below).
6. **Groundedness.** Both generated outputs go through the claim-level check of section 8. Tickets and pages are untrusted text, marked as such in the prompt (`to_untrusted_block`).
7. **Addendum, no LLM.** The other relevant tickets and documents (the remaining gate-approved records) are listed as ID, title, link, status and `last_updated`, marked "not checked". No call, no rewriting. It uses the paging of section 2b.1 (`/more`). Open question: whether gate-rejected runners-up may also be listed, labelled as lower ranked.

**Notes for the engineer (document check).** Each note is a typed object, not free text: `type` (`version_mismatch`, `deprecated_command`, `internal_contradiction`, `missing_prerequisite_or_rollback`, `destructive_step_without_backup`, `stale_page`, `conflicts_with_ticket`), the quoted passage, what is wrong, `severity` and `basis` (`stated_in_document` or `model_knowledge`; the second is shown as "from model knowledge, verify against the official documentation"). At most 5 notes, strongest first, destructive steps (`DROP`, `RESET MASTER`, a restart of a primary) at the top severity; no block at all when nothing was found, so warnings keep their weight. The page stays verbatim in Section 1 and is never edited silently; where a step is outdated for the version, the guide shows the original step beside the corrected one. A step that contradicts the approved ticket's resolution is a `conflicts_with_ticket` note citing both sources. Evals: golden pages with planted issues (an outdated command, a missing backup, a contradiction) measure whether each is found, and clean pages measure that no note appears.

**Notes for the engineer (ticket check).** Same note shape as the document check (typed, quoted passage, severity, `basis`, at most 5, none when clean), with ticket-specific types: `version_mismatch`, `removed_or_renamed_command_or_setting`, `possible_typo`, `fix_may_no_longer_apply`, `destructive_step`, `conflicts_with_document`. A performance fix often belongs to one release: a variable whose default changed, a bug fixed in a later minor version, a command that no longer exists. Two layers catch it. **Python first, no LLM:** the same `detect_engine_version()` runs over the ticket's description and comments (and its version metadata, if any); when the ticket's version differs from the engineer's by a major or minor release, the `version_mismatch` note is added by code. **Then the LLM** reads the resolution against the engineer's version for removed or renamed commands and settings, changed defaults, and `fix_may_no_longer_apply` (the cause was a bug that a later release fixed). **Typos:** a command or setting name that looks wrong (`innodb_buffer_pool_sze`) is flagged as `possible_typo` with the suggested spelling shown in the note only; the generated resolution copies every command from the ticket exactly as written and never corrects it silently. Later option: a Python check of setting names against the variable list of the engineer's version (`SHOW VARIABLES` output or the documented list), which finds typos without an LLM. A note never turns a `confirmed_fix` verdict into a different one; it tells the engineer what to verify before running the command. Evals: golden tickets with a planted typo, a command from an older version and a bug that was fixed later; clean tickets must produce no note.

**Cost.** The gate plus up to two calls per question; the version step costs nothing.

**Tests.** Version extraction is pure Python, so it gets ordinary unit tests with many phrasings and no API calls. The ask-and-resume path is tested with a fake LLM. New golden cases for the LLM steps: a reopened ticket, a workaround-only ticket, a page written for an older version, and a missing or ambiguous version.

### 8b. Outside knowledge with web search: tiered sources (decided 2026-12-27, not built)

Section 2 answers from the symptom alone. Today its web search is off by default and limited to an official-sites allowlist, so a DBA who compares it with a browser answer built on forums and vendor blogs may find it thinner. The fix is wider sources with visible trust levels, not a promise of parity; whether it is enough is measured (below).

**Tiers.** The allowlist (`web_search.domains`) becomes three named lists in `config/default.yaml`:

| Tier | Examples | Shown as |
|---|---|---|
| `official` | `postgresql.org`, `dev.mysql.com`, `mariadb.com`, the cloud vendors' documentation | "official documentation" |
| `expert` | `docs.percona.com`, Percona and other engineering blogs | "expert / vendor" |
| `community` | `dba.stackexchange.com` (already allowed today), Stack Overflow, Reddit database communities (not yet tested: some sites block crawlers, so whether the search tool reads them is checked first) | "community, unverified" |

**Tiers label sources; they do not route questions.** Claude's search tool takes one domain allowlist per request, so the hard controls are the domain list passed in each call, `max_uses` and the redaction. Two modes:
- **A, one call with all tiers (default).** The prompt says to prefer official sources and to use community answers only when official ones do not cover the problem. Python maps every cited URL to its tier, so the labels are deterministic, not the model's claim. A claim that rests on community sources only carries a warning.
- **B, escalation (`web_search.escalate: true`).** Call 1 allows `official` only. If it returns no citations, or says the sources do not cover the problem, call 2 widens to all tiers. Community content then appears only when official sources fail; the cost is a second call and more latency.
- Not planned: routing by question type (an error code to the official docs, a best-practice question to the community). Classifying questions this way is brittle and would need its own evals.

**Mode `open`.** For customers who allow it, `web_search.mode: open` can use Gemini's search grounding instead: more breadth, no domain control. Redaction still runs first.

**On by default in the deployed service**, with the redaction and the "unverified" label unchanged. The cited URLs are listed under the answer with their tier.

**Measuring confidence.** A blind comparison on about 20 real incidents puts Section 2 next to a browser Gemini answer with the sources hidden, and a DBA picks the better one. The result decides between mode A and B and whether the tiers need widening. The positioning does not depend on beating a browser at breadth: the system adds what a browser cannot see, namely the internal tickets and standards and the version-checked resolution.

### 8c. Decisions that change over time: supersession (proposed 2026-12-28, not built)

> **Design only.** This is built in the private product, not in this repo (decided 2026-12-28).

Similarity search ranks by match, not by date. When a team changes its mind (a standard replaced, a fix reversed, a runbook step revised), the old record can outrank the new one and the answer mixes both. This section adds a decision store with explicit replacement, independent of the source.

**Tables.** `kb_decisions` (one row per firm decision extracted at ingest: `topic` for display and search text only, `decision`, `decided_on` (the date it was made, never the upload date), `quote`, `source_id`, `status` `active` / `superseded`, `project`, `confidence`) and `decision_relations` (`older_id`, `newer_id`, `relation`: `supersedes`, `partially_supersedes`, `confirms`, `contradicts`; `gate_reason`). The edges are the source of truth; `status` is derived. Source text stays in the normal collections (section 3.5) for citations.

**Ingest.**
1. Extract firm decisions only, each with its quote. Keep the original wording; do not paraphrase it.
2. Candidates: hard filter on project (and access rights), then hybrid search on `"{topic}: {decision}"`, top 5 to 10. Topic is not a filter, because the LLM labels the same subject differently each time.
3. A gate with a Pydantic schema judges the new decision against each candidate and returns the relation plus, for a partial one, the remaining scope. It compares `decided_on`, not ingestion order.
4. One **rebuild function** over the connected `supersedes` / `partially_supersedes` edges sorts by `decided_on` and derives `status` and `superseded_by`. Late uploads get the same result as chronological ones: a record older than the active one is stored as already superseded, and a middle insertion is judged against both neighbours. Only new pairs call the LLM.
5. Partial supersession retires the replaced scope and writes a new active row for what still holds (`derived_from` link). A reversal is a newer decision superseding the previous one.

**Postgres.** Edge writes, the new row and the rebuild run in one transaction under `pg_advisory_xact_lock(hashtext(project))` (`FOR UPDATE` cannot lock rows that don't exist yet). Partial index `(project, decided_on) WHERE status = 'active'`, with the same condition on the vector index. Pinecone and Qdrant: `status` as filterable metadata, updated by the rebuild.

**Query.** Decision questions search active rows only, state the change with dates, and cite the quote. Two active rows that disagree are shown as a conflict, not merged; no match means "no decision found". History questions return the chain by date. Questions about options or context use a separate route over the source collections, labelled "discussed, not decided".

**Controls and tests.** Every edge keeps `gate_reason`; low-confidence verdicts go to a review list and an edge can be undone (the rebuild recomputes). The rebuild is pure Python: unit-test every arrival order of the same decisions and assert the active head never changes (oldest, newest, middle, partial, reversal, same day). Golden sequences for the gate go next to `triage_golden.json`.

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
START → detect_engine → [query_ticket_history ∥ query_how_to_documents ∥ query_supporting_documents]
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

### 12.1 Where the MCP server runs: databases behind a network boundary

In many companies the database cannot be reached from a laptop; work happens from a pod, a bastion host or a VPN-only network. A stdio MCP server (started by the client as a local process) would then run in the wrong place. The rule: **run the server where the data is, and let the agent reach it by URL.**

| Option | When | Notes |
|---|---|---|
| **MCP server as a pod, streamable HTTP transport** | default for a customer cluster | sits next to the database with its own service account and a network policy; the agent connects to its internal URL; only the MCP port is exposed, never the database |
| **The whole agent in the cluster** (API pod plus MCP pod) | FDE deployments, "data never leaves" | the engineer calls the API; the only outbound traffic is the LLM provider the customer allows; the Docker image and `k8s/` manifests are the delivery unit |
| `kubectl port-forward` to the MCP pod | development only | depends on one engineer's session and credentials |
| Bastion or jump host | when pods are not allowed for this | slower and harder to audit |

**Prerequisite for every diagnosis: the place that runs it can reach the database.** A diagnosis started from the UI runs on the server side (the API pod or the MCP pod), and one started from an engineer's laptop runs on the laptop. Both need a network path to the database endpoint in the inventory, a read-only database user and the secret behind `credentials_ref`. If the laptop cannot reach the database (VPN-only, private subnet), the laptop session uses the MCP server in the cluster by URL instead. This is checked at setup (implementation guide, A7), not discovered during an incident.

What the customer's security team will ask for, so the server is built for it from the start:
- **Read-only database user** (diagnostic views and `SELECT`), plus a SQL check that rejects anything but reads, query timeouts and row limits.
- **Authentication on the MCP endpoint** (SSO or OAuth, not an open port). The caller's identity is carried through so the audit log shows who ran what.
- **TLS and a network policy** that lets only the agent's pods reach the server.
- **An audit log** of every tool call.

Implementation: one setting (`mcp.transport: stdio | http`) selects the transport, the server is containerized with the same base image, and `k8s/` gains a deployment and service for it. stdio stays for local use with Claude Desktop and Claude Code.

**Database credentials come from a secrets manager, never from the image, a config file or an environment variable.** The server reads them through a small credentials provider with these implementations, so the customer's choice does not change the server code:

| Provider | How it works |
|---|---|
| **Vault dynamic credentials** (preferred) | Vault's database secrets engine creates a temporary read-only user per lease (for example 1 hour) from a read-only role and drops it when the lease ends; a leaked credential expires on its own and the audit trail names the pod that asked |
| **Cloud IAM database authentication** | Aurora or RDS: the pod's IAM role mints a short-lived token; no password exists |
| **Secrets Manager with rotation** | the password is stored and rotated; the server reads it at startup (the Aurora target already does this) |
| Environment variables | local development only |

The pod authenticates to Vault with its Kubernetes service account, so it carries no Vault token of its own; alternatively the External Secrets Operator or a Vault agent sidecar mounts the secret as a file and the server never learns where it came from. The server must survive expiry: on an authentication error or an expired lease it fetches fresh credentials and reconnects. The database role is read-only whatever the provider.

---

### 12.3 Secrets: API keys and tokens from Vault (decided 2026-12-29, built 2026-12-30 as `secret_resolver.py`; build tracker A17)

One rule for every credential the system uses: the Jira, Confluence and Notion tokens, the LLM and embedding keys, the Pinecone key, the database credentials of 12.1 and the `credentials_ref` of the cluster inventory. **Code and config hold a reference, never the value**, and one small resolver turns the reference into the secret at the moment it is needed.

**References.** A setting names where its secret lives: `env:ATLASSIAN_API_TOKEN`, `file:/var/run/secrets/atlassian/token`, `vault:secret/data/acme/atlassian#api_token` (KV v2 path, then the field) or `awssm:arn:aws:secretsmanager:...#password`. A bare name is read as `env:` so today's `.env` setups keep working.

**The resolver** (`secret_resolver.py`, plain functions; not `secrets.py`, which would shadow the standard library module): `get_secret(ref) -> str`, with these providers behind it.

| Provider | Use | Notes |
|---|---|---|
| `env` | laptop and local Docker | the default; `.env` is gitignored |
| `file` | pods where the External Secrets Operator or a Vault agent sidecar mounts the secret | read at each use, so a rotated file is picked up |
| `vault` | the preferred hosted provider | KV v2 for API tokens; the database secrets engine for short-lived database users (12.1) |
| `awssm` | AWS customers | what the Aurora target already uses |

**How the agent authenticates to Vault.** In a pod, with the Kubernetes auth method: the pod's service account token is exchanged for a short-lived Vault token (`POST /v1/auth/kubernetes/login`, a role bound to the service account and namespace). The pod holds no standing Vault token. On a laptop, the engineer's own `vault login` token (`VAULT_TOKEN`) is used. `VAULT_ADDR` (and `VAULT_NAMESPACE` for Enterprise) come from the environment.

**Per tenant, least privilege.** Paths are `secret/data/<tenant_id>/<source>`; the Vault policy of a tenant's role can read only its own prefix, so a bug cannot read another tenant's token (it matches the tenant isolation rule of section 3). The sync job's role is read-only on the source tokens; the answering path has no access to them at all.

**Caching and expiry.** Values are cached in memory for `secrets.cache_ttl_seconds` (default 300) and never written to disk, logs or traces. On a 401 or 403 from the source, or an expired Vault lease, the caller drops the cached value, fetches once more and retries once, so a rotated token or a renewed lease needs no restart. Vault down on first use: the run fails with a clear message naming the reference, not the value. Vault down after startup: the cached value keeps working until its TTL, then the same message.

**Rules.** Secret values are redacted in logs and LangSmith traces (the existing `redact_secrets` patterns are extended to the tokens' shapes). Evals and unit tests use a fake provider. The resolver is generic, so it belongs to the core (type G), not the database pack.

### 12.2 Code execution and sandboxes (decided 2026-12-29)

**No code sandbox is needed today, and none is planned.** The agent runs a fixed set of read-only tools (retrieval, the ticket and document checks, and later the diagnostics MCP server of 12.1, which rejects anything but reads). It never runs code the model wrote, so the risk a code sandbox contains does not exist in this design. LangSmith Sandboxes (managed microVMs for running agent-generated or untrusted code) are therefore not used.

Two other things called "sandbox" are unrelated: the demo or trial tenant with invented data (the private design, W7b.1) and the fault-injection test harness (`agentic-testing-and-enterprise-access-plan.md`).

**Trigger to revisit:** a tool that must execute generated code, for example `terraform plan` for the Terraform guardian, or a Python analysis of exported metrics. Then:
- **Customer data inside their network (default):** run it as our own container where the data is (12.1): a Kubernetes Job or pod, no outbound network beyond what the tool needs, read-only filesystem, a scoped read-only role and no other credentials, CPU and time limits, and gVisor or Kata for stronger isolation. Nothing leaves the customer's network.
- **Demo and sandbox tenant only (invented data):** a hosted code sandbox (LangSmith Sandboxes, E2B, Modal) is acceptable, because no customer data is involved.
- A hosted sandbox is not used with customer data: the code and its inputs would run on a third party's infrastructure.

## 12a. Web interface (lightweight)

A small browser front end on the same flow as the CLI, so a reviewer can try it without a terminal.

- **Backend: FastAPI** with `POST /query`, `POST /followup`, `POST /more`, `GET /ingest/status`. Each endpoint calls the same functions as `run_query()` (section 2b); the CLI and the web page are two thin clients of one flow.
- **Front end: one server-rendered page with HTMX** (Jinja templates, no JavaScript build step): a symptom box, the answer sections from 2b with "Show more" buttons per section, the groundedness badge on the summary, and a link to the LangSmith trace of the request.
- **Tenant switcher** (Acme / Globex) in the header: the same question asked as each tenant returns only that tenant's records, so visitors can see the isolation work. Each tenant is a separate demo login; the tenant comes from the session, never from a form field.
- Read-only: no write action exists in the UI, as in the rest of the design.
- Shown in the README as a short GIF; a hosted demo is optional (cost).

## 12b. Multimodal input: screenshots of errors and dashboards

Engineers paste screenshots into incident channels: an error dialog, a terminal with `psql` output, a Grafana or CloudWatch panel. The assistant accepts an image as the question, turns it into a symptom, and runs the normal flow; retrieval, the gate and the cited answer don't change.

```
screenshot ──► extract_symptom_from_image()  (vision model)
                 → error text, error code, engine + version, visible metrics and times
             ──► redact()  (hosts, IPs, emails, keys: screenshots carry them)
             ──► symptom text ──► run_query(): search → rerank → gate → cited answer
```

```python
# in run_query(), before retrieval
if request.image is not None and cfg.multimodal.screenshot.enabled:   # on: a common way incidents are reported
    extracted = extract_symptom_from_image(request.image, cfg=cfg.multimodal.screenshot)   # Pydantic: error_text, error_code, engine, metrics, times
    symptom = redact(compose_symptom(extracted, request.text), cfg=cfg.redaction)
```

- **Model**: a vision-capable model from the `fast` tier (Claude Haiku or Gemini Flash accept images), asked for **structured output** (`ScreenshotSymptom`: `error_text`, `error_code`, `engine`, `version`, `metrics`, `time_window`), so the extraction is checkable and the rest of the flow gets plain text.
- **Dashboards**: the extraction prompt asks for what changed and when ("p99 latency up at 02:00, CPU flat, replica lag rising"), which matches how past tickets describe incidents.
- **Shown to the engineer**: the extracted symptom is displayed above the answer ("I read: …"), so a misread is visible and can be corrected with a follow-up.
- **Redaction** runs on the extracted text before anything is logged, traced or searched.
- **Eval**: 15–20 screenshots (error dialogs, terminal output, dashboard panels; synthetic, no customer data) with the expected ticket or runbook; scored on extraction accuracy (error code, engine) and on whether the right ticket is approved, next to the text-only golden set.
- **Web UI**: an image upload / paste box next to the symptom field (section 12a).

```yaml
multimodal:
  screenshot:
    enabled: true
    model_tier: fast             # vision-capable model in the fast tier
    max_image_mb: 5
    show_extracted_symptom: true
```

## 13. Configuration

One `config.py` with Pydantic settings models (`ChunkConfig`, `EmbeddingConfig`, `RetrievalConfig`, `RerankerConfig`, `JudgeConfig`, `GateConfig`, `TenantConfig`), loaded from `config/default.yaml` and overridable by environment variables. Every run records its full config (and the seed or sync fingerprint) in the eval results and in the trace metadata, so any score can be traced back to the exact settings, as `compare_baseline.py` does today.

### 13.0 How configuration is defined, loaded and checked

**Industry practice followed here**: configuration lives in a file outside the code, is layered (file defaults → environment → command line), validated into typed objects at start-up, and recorded with every result; secrets never go in it.

| Layer | Where | Used for |
|---|---|---|
| 1. Defaults | `config/default.yaml` in the repo | every decision, readable in one place (the "decision panel") |
| 2. Environment | variables such as `APP__SENTENCE_WINDOW__ENABLED=false` | per deployment or per tenant (twelve-factor "config in the environment") |
| 3. Command line | `--set auto_merge.merge_ratio=0.6` | one experiment, e.g. a row of the retrieval eval matrix (section 4.1) |
| Validation | Pydantic models in `config.py` | wrong names or types fail at start-up, not halfway through a run |
| Secrets | `.env` locally, AWS Secrets Manager in the cloud | never in the YAML |

**The decision panel** (`config/default.yaml`, retrieval part): each optional technique is a block with an `enabled` y/n switch first, then its parameters, and each setting says whether changing it needs a **re-index** (storage setting) or not (query setting):

```yaml
sentence_window:
  enabled: true            # y/n                     storage: embed one sentence per row (re-index after changing)
  size: 2                  # sentences each side      query: change freely
  merge_overlaps: true     #                          query
auto_merge:
  enabled: true            # y/n                     storage: sentences carry their section / parent ids
  parent_unit: section     # section | 512_tokens     storage
  merge_ratio: 0.5         # > this share hit → send the parent   query
llm_context:
  enabled: false           # y/n, off until the eval shows a gain   storage: written once per chunk at ingestion
  model: ollama:qwen3:8b   # local open-weight by default; anthropic:claude-haiku-5-5 to compare   storage
  prompt_version: v1       #                          storage
  max_tokens: 100          #                          storage
search: {mode: hybrid, top_k: 5, token_budget: 1500}                 # query
rerank: {enabled: true, model: BAAI/bge-reranker-v2-m3, revision: <pinned>}   # query
models: {embedding: gemini-embedding-001, dimensions: 768}          # storage
```

Both `sentence_window.enabled` and `auto_merge.enabled` on = the combined mode (send the section where hits cluster, a window elsewhere; section 4.1, eval matrix).

**Loading: first line of `main`, never at import.** Modules contain only definitions; nothing reads files, environment or builds clients when imported (the unit-test fake-key bug of 2026-12-10 is the reason this rule matters). Each entry point loads, overrides and validates once, checks storage, then passes `cfg` explicitly:

```python
# app/run_query.py
import sys                                            # 1. imports only
from config import load_config, check_storage_matches
from retrieval import search_sentences, grow_windows, merge_sections

def run_query(cfg, tenant, symptom):                  # 2. functions receive cfg; they never read files
    hits = search_sentences(tenant, symptom, cfg=cfg.search)
    if cfg.sentence_window.enabled and cfg.auto_merge.enabled:      # combined
        passages = merge_sections(hits, cfg=cfg.auto_merge, fallback_window=cfg.sentence_window.size)
    elif cfg.auto_merge.enabled:
        passages = merge_sections(hits, cfg=cfg.auto_merge)
    elif cfg.sentence_window.enabled:
        passages = grow_windows(hits, size=cfg.sentence_window.size)
    else:
        passages = hits
    ...

def main():
    cfg = load_config("config/default.yaml", overrides=sys.argv[1:])   # 3. first line of main: file → env → CLI, validated
    check_storage_matches(cfg)                                         # refuse to run if the index was built differently
    run_query(cfg, tenant=..., symptom=...)

if __name__ == "__main__":
    main()
```

**Storage settings are checked.** `run_ingestion` writes the storage settings it used (and a hash of them) to the store; `check_storage_matches` compares them with the loaded config at the start of `run_query` and stops with "re-index needed" on a mismatch, the same idea as v1's seed fingerprint. Query settings can change between runs without re-indexing.

**Recorded**: every eval result and trace carries the full resolved config (after overrides) and its hash.

### 13.1 Model tiers

Models are chosen by **tier**, and each step points at a tier rather than naming a model. Tiers are defined once in `config/default.yaml`; `llm/models.py` has one function, `build_chat_model(cfg)`, that turns a tier's settings into a model object; `run_query()` builds the models it needs and passes each step its model, so the entry point shows which tier every step uses. Nothing builds a model when a module is imported.

| Tier | Model category (LangChain Academy terms) | Used for | Hosted default | Local profile |
|---|---|---|---|---|
| `local` (no API cost) | open-weight, task-specific (not chat models) | embeddings (local profile), cross-encoder reranker, groundedness check, PII redaction | bge reranker, HHEM / MiniCheck | same |
| `fast` (cheapest, lowest latency) | proprietary & conversational, small | relevance gate, routing, query rewriting, general guidance, follow-up chat, sampled judges | Claude Haiku 5.5 or Gemini Flash-Lite | small open-weight LLM (vLLM / Ollama) |
| `standard` | proprietary & conversational, mid-size | grounded summary of approved records, summary of live Jira / Confluence content | Claude Sonnet 5.5 | mid-size open-weight LLM |
| `strong` (rare) | advanced reasoning | planning a complex investigation (deep-agent orchestrator), calibrating judges in offline evals | Claude Opus 5.5 | largest open-weight reasoning model the hardware allows |

**How this maps to the course's three model categories.** LangChain Academy groups models as:

| Category | Strengths | Course examples (dated; current equivalents in the tier table) |
|---|---|---|
| Proprietary & conversational | fluent conversation, instruction following, general tasks | Claude Haiku / Sonnet, GPT-4.1, Gemini Flash |
| Advanced reasoning | multi-step problem solving, math, code, logic-heavy tasks | Claude Opus, o3, Gemini Pro |
| Open-source & open-weight | local or private deployment, lower cost, full control | Llama, Mistral, Qwen |

These are really **two separate choices**, which is why the tiers keep them apart: **how capable** the model needs to be (conversational → reasoning) and **where it runs** (a vendor API, or open weights you host). Open-weight models also come in conversational and reasoning sizes, so the "never leaves" profile keeps the same tiers and swaps the hosted models for open-weight ones of matching capability. Reasoning models think longer before answering: better on multi-step planning, slower and dearer per call, and unnecessary for the short, structured gate and summary steps.

```yaml
model_tiers:
  fast:     {provider: anthropic, model: claude-haiku-5-5,  timeout_s: 60,  max_retries: 2}
  standard: {provider: anthropic, model: claude-sonnet-5-5, timeout_s: 90,  max_retries: 2}
  strong:   {provider: anthropic, model: claude-opus-5-5,   timeout_s: 180, max_retries: 2}
steps:
  gate:                   {tier: fast}
  guidance:               {tier: fast}
  followup:               {tier: fast}
  grounded_summary:       {tier: standard}
  live_summary:           {tier: standard}
  investigation_planner:  {tier: strong}
  judge_answer_relevance: {tier: fast}
```

```python
gate_model    = build_chat_model(cfg.model_tiers[cfg.steps.gate.tier])
summary_model = build_chat_model(cfg.model_tiers[cfg.steps.grounded_summary.tier])
```

- A new model version is a one-line change to its tier; every step on that tier moves together.
- The local profile maps the same tier names to local models; no step changes.
- A step moves up or down a tier only when its eval says so (e.g. if the gate passes the golden evals on `fast`, it stays there). A step may name a model directly when an eval justifies it.
- No silent fallback to another model in eval runs; every result and trace records the step, its tier, the exact model and its version. Cost per tier and per step appears in the usage log (section 14).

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
| `classify_document_category` puts labelled runbooks, standards and notes in the right category and records the deciding rule | unit |
| `narrow_candidates`: one strong hit returns one item, several close hits return several, nothing above the floor returns none; an empty category shows its "none found" line | unit |
| Paging: `/more tickets` shows the next page in rank order, reserve items go through the gate when `gate_on_more` is on, the hint disappears when a section is exhausted; `/show tickets 8` overrides the YAML and CLI values for the session | unit, fake gate |
| `kb-obsolete` label → excluded from retrieval; removed label → back; deletion → gone | unit + integration |
| Chunker: neighbour and parent IDs consistent; `auto_merge` never exceeds `token_budget` | unit |
| Source mapping: a structured and an unstructured version of the same incident both become records with the same engine, finished status and resolution; an unlabelled runbook under the mapped parent page is ingested, template pages are not | integration (Atlassian test site) + unit with recorded API responses |
| LLM normalisation never invents a field: missing information comes back as `not stated` | unit, fixed rows |
| Gate evals on `triage_golden.json` keep their thresholds | eval (`RUN_EVALS=1`) |
| Triad evaluators: accuracy on the labelled rows per judge config | eval |
| Groundedness checker catches an injected invented ticket ID or command | unit, fixed rows |
| Screenshot extraction: error code and engine read correctly on the screenshot eval set; host names and IPs in the image are redacted before search and tracing | eval + unit |

The fast unit tests stay network-free (fakes for connectors, stores and models), as in v1.

---

## 16. Proposed layout

```
dbre_agent/
  config.py
  tenancy/      tenants.py, crypto.py (KMS envelope), secrets.py
  sources/      base.py, jira.py, confluence.py, gdocs.py, convert.py (ADF/XHTML → markdown)
  ingest/       pipeline.py, sync_state.py, lifecycle.py (obsolete, delete, purge), categories.py (classify_document_category)
  chunking/     strategies.py
  enrichment/   context.py (write_chunk_context: LLM-written chunk context, local open-weight model by default)
  embedding/    embedder.py (cache kept)
  stores/       base.py, pgvector.py, pinecone.py, qdrant.py
  retrieval/    query.py, categories.py (query_ticket_history, ...), narrow.py, sentence_window.py, auto_merge.py, filters.py
  rerank/       cross_encoder.py
  gate/         relevance_check.py
  evaluation/   context_relevance.py, groundedness.py, answer_relevance.py, registry.py, triad.py
  graph/        state.py, nodes.py, build.py
  mcp/          server.py, clients.py
  web/          api.py (FastAPI), templates/ (Jinja + HTMX)
  input/        screenshot.py (extract_symptom_from_image)
  observability/ usage.py, tracing.py
tools/          populate_sources.py
```

Plus `app/run_query.py` and `app/run_ingestion.py` (section 2a), the two readable entry points.

The v1 modules (`helper/*`, `vectordb_rag_troubleshooting.py`, `seed.py`) are **not moved**; they stay as the reference implementation while each step is rewritten in this layout with its full parameter list. The v1 tests and `triage_golden.json` evals are the check that the rewrite behaves the same (or better, with numbers). v1 files are deleted only once the new flow passes the same evals. Domain-specific parts (engine detection, gate prompt, DBRE fields) stay in `gate/` and `retrieval/filters.py`, so the core pipeline stays domain-neutral.

---

## 17. Build order

1. Layout + config objects + `run_query()` written as the full call list with stub functions (returns fixed data), so the flow runs end to end on day one; then replace stubs one at a time, rewriting from v1, each with a unit test.
2. Tenancy: `tenant_id` everywhere, RLS, Pinecone namespaces, the isolation tests (with seed data, before any real source).
3. Collections (`kb_sources`, `kb_tickets`, `kb_documents`, partitioned by tenant); two free Atlassian sites; `populate_sources.py`; Jira connector (`seed_full`, `sync_incremental`, `retire_obsolete`).
4. Confluence connector; then Google Docs.
5. Chunker with sentence and parent indexes; `query_vector_db()` strategies; strategy eval on real documents; then `write_chunk_context` with a local open-weight model (Ollama) vs Claude Haiku, measured with the paraphrase eval and the golden set before it is switched on.
6. LangGraph flow with checkpointer; LangSmith tracing with tenant metadata.
7. Grounded summary + local groundedness checker; triad evaluators ported from `ai-benchmarks`.
8. LangSmith datasets, experiments, online evaluator, alerts; cost report.
9. MCP: Atlassian client tools; our MCP server with tenant-scoped auth.
10. Web interface (section 12a) with screenshot input (section 12b); Qdrant backend; KMS envelope encryption; deployment (E-018).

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
8. Narrowing thresholds per category (`min_score`, `relative_cutoff`, `max_items`): calibrate on the eval set; start values in section 2b are guesses.
9. Document categories: are the rules (labels, spaces, folders, title words) enough for the two tenants' real pages?
10. "Show more": hint line + `/more` (default), or the interactive y/N prompt (`display.ask_before_more`)? And should newly shown items update the summary automatically?
11. Chunk-context model: which local open-weight model (size vs quality vs ingestion time) and whether its gain justifies the ingestion cost, decided by the paraphrase eval and the golden set.
12. Embedded unit for long documents: one sentence (single index serving windows, auto-merging and the combined mode) or ~128-token leaves; decided by the retrieval eval matrix in section 4.1.
13. Supersession (section 8c): is "newest decision wins" always right, or can a decision be reversed without being recorded? If so, add a manual override or review flag.
