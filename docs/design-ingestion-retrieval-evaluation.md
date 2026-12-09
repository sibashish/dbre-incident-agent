# Design: real-source ingestion, multi-tenant retrieval and evaluation

Status: **draft for review**, 2026-12-08. Tracker items: E-023 (real Jira and Confluence), E-015 / E-016 / E-022 (LangSmith tracing, datasets, RAG-triad judges), E-017 (LangGraph flow), E-018 (deployment), plus the standing requirements (real incremental ingestion, two-tenant isolation, cost logging, monitoring).

This repo is the last public project before the private, generalised product. It should show, end to end, how a production RAG agent is built: real sources, incremental sync, tenant isolation, a measured retrieval pipeline, an LLM gate, evaluation that runs offline and in production, and the LangChain stack where it helps. Every component is a plain Python function with a config object, so models and parameters can be swapped without touching the flow, and each choice is backed by an eval rather than a guess.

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
- Slack ingestion (same connector pattern; add after the three sources work).
- A UI beyond the CLI and LangGraph Studio.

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
    Q[symptom] --> RT[retrieve] --> RR[cross-encoder rerank] --> GT{RelevanceCheck gate}
    GT -- off-topic --> X[reject]
    GT --> S1[Section 1: references verbatim]
    GT --> GS[grounded summary] --> GC[groundedness check, local model]
    Q --> S2[Section 2: AI guidance] 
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

```python
def run_query(tenant_id: str, cfg: AppConfig) -> None:
    tenant = load_tenant(tenant_id, cfg=cfg.tenancy)

    # ── 1. Symptom ────────────────────────────────────────────────────────────
    symptom = ask_symptom(prompt="Describe the database symptom: ", max_chars=cfg.app.max_symptom_chars)
    engine = detect_engine(symptom, families=cfg.retrieval.engine_families)     # None if 0 or 2+ engines named

    # ── 2. Retrieve from both collections ─────────────────────────────────────
    runbook_hits = query_vector_db(tenant, symptom, collection="dba_runbooks", engine=engine,
                                   store=cfg.store, embedding=cfg.embedding, cfg=cfg.retrieval.runbooks)
    playbook_hits = query_vector_db(tenant, symptom, collection="dba_architecture_standards", engine=engine,
                                    store=cfg.store, embedding=cfg.embedding, cfg=cfg.retrieval.playbooks)

    # ── 3. Rerank ─────────────────────────────────────────────────────────────
    if cfg.rerank.runbooks.enabled:    # on: ranks the right ticket first in every golden case
        runbook_hits = rerank_with_cross_encoder(symptom, runbook_hits, cfg=cfg.rerank.runbooks)
    if cfg.rerank.playbooks.enabled:   # off: both tested models ranked playbooks worse than vector search
        playbook_hits = rerank_with_cross_encoder(symptom, playbook_hits, cfg=cfg.rerank.playbooks)

    # ── 4. Context relevance on retrieval ─────────────────────────────────────
    if cfg.triad.on_retrieval:         # off: the reranker and the gate already judge relevance
        retrieval_verdict = check_context_relevance(symptom, runbook_hits + playbook_hits,
                                                    cfg=cfg.judges.context_relevance)
        log_verdict(tenant, retrieval_verdict, step="retrieval")

    # ── 5. Relevance gate (Pydantic RelevanceCheck) ───────────────────────────
    gate = check_relevance_gate(symptom, runbook_hits, playbook_hits, cfg=cfg.gate)
    if not gate.is_valid_db_issue:
        display_rejection(gate)
        return
    approved = select_approved_records(runbook_hits, playbook_hits, gate)

    # ── 6. Generate ───────────────────────────────────────────────────────────
    summary = None
    if cfg.answer.grounded_summary.enabled:    # on: the only generated text grounded in internal records
        summary = summarize_approved_records(symptom, approved, cfg=cfg.answer.grounded_summary)
    guidance = generate_general_guidance(redact(symptom, cfg=cfg.redaction), cfg=cfg.answer.guidance)  # symptom only

    # ── 7. Check the answers ──────────────────────────────────────────────────
    summary_verdict = None
    if summary and cfg.triad.on_summary:       # on, every answer, local model: cheap enough to always run
        summary_verdict = check_groundedness(summary.text, approved, cfg=cfg.judges.groundedness_local)
    guidance_verdict = None
    if should_sample(cfg.triad.guidance_sample_rate):   # 10%: LLM judge, too costly for every answer
        guidance_verdict = check_answer_relevance(symptom, guidance.text, cfg=cfg.judges.answer_relevance)

    # ── 8. Compose and show ───────────────────────────────────────────────────
    response = compose_answer(references=approved, summary=summary, summary_verdict=summary_verdict,
                              guidance=guidance, guidance_verdict=guidance_verdict, cfg=cfg.display)
    display_response(response, cfg=cfg.display)
    log_usage(tenant, feature="query", steps=collect_step_usage())

    # ── 9. Follow-up loop (section 2d) ────────────────────────────────────────
    history = start_history(symptom, response, max_messages=cfg.conversation.max_messages)
    while True:
        followup = ask_followup(prompt="Follow-up (/help, exit): ")
        if followup.kind == "exit":
            break
        reply = answer_followup(tenant, followup, history, approved, cfg)
        display_response(reply, cfg=cfg.display)
        history = add_to_history(history, followup, reply, max_messages=cfg.conversation.max_messages)
```

The config objects make every parameter visible and named in one file. For example, `cfg.retrieval.runbooks` in `config/default.yaml`:

```yaml
retrieval:
  runbooks:
    search_mode: hybrid          # dense | sparse | hybrid
    alpha: 0.5                   # hybrid weight of dense vs sparse
    context_strategy: chunk      # chunk | sentence_window | auto_merge
    window: 2                    # sentences each side (sentence_window)
    merge_ratio: 0.5             # auto_merge: merge when more than this share of children match
    merge_levels: 2              # auto_merge: 2 levels (3 was worse in the benchmark)
    fetch_k: 9                   # over-fetch for the reranker
    top_k: 9
    token_budget: 1500
    filters: {lifecycle: active}
rerank:
  runbooks:  {enabled: true,  model: BAAI/bge-reranker-v2-m3, revision: <pinned>, top_n: 3, device: cpu}
  playbooks: {enabled: false, model: BAAI/bge-reranker-v2-m3, revision: <pinned>, top_n: 3, device: cpu}
triad:
  on_retrieval: false
  on_summary: true
  guidance_sample_rate: 0.1
judges:
  groundedness_local: {provider: local-hhem, model: vectara/hallucination_evaluation_model, threshold: 0.5}
  answer_relevance:   {provider: claude, model: claude-haiku-5-5, prompt_version: v1, threshold: 2}
  context_relevance:  {provider: claude, model: claude-haiku-5-5, prompt_version: v1, threshold: 2}
```

For a one-off experiment, a config object can be built inline in the entry point so every value shows at the call:

```python
runbook_hits = query_vector_db(tenant, symptom, collection="dba_runbooks", engine=engine,
                               store=cfg.store, embedding=cfg.embedding,
                               cfg=RetrievalConfig(search_mode="hybrid", context_strategy="auto_merge",
                                                   merge_levels=2, fetch_k=9, top_k=9, token_budget=1500))
```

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
    retired_docs = connector.retire_obsolete(tenant, cfg=cfg.lifecycle)  # kb-obsolete label, [OBSOLETE] prefix, deletes
    if mode == "seed" or cfg.lifecycle.reconcile_ids_nightly:           # on: catches deletes that sent no webhook
        retired_docs += find_deleted_by_reconciliation(tenant, connector, cfg=cfg.lifecycle)

    # ── 3. Normalise and skip unchanged ───────────────────────────────────────
    docs = normalise_documents(source_docs, cfg=cfg.normalise)          # ADF / XHTML → markdown, content hash
    changed_docs = skip_unchanged_documents(tenant, docs)               # same content_hash → no re-embedding

    # ── 4. Chunk, embed, store ────────────────────────────────────────────────
    chunks = chunk_documents(changed_docs, cfg=cfg.chunking)            # keeps sentence indexes and parent IDs
    embedded_chunks = embed_chunks(chunks, cfg=cfg.embedding)           # one model per store, cached
    stored_count = store_chunks(tenant, embedded_chunks, collection=collection_for(source), cfg=cfg.store)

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
    if followup.kind == "live_jira":                   # /jira DBRE-104
        live_item = fetch_live_issue(tenant, issue_key=followup.arg, cfg=cfg.mcp.atlassian)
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
- `fetch_live_issue`, `fetch_live_page` and `fetch_db_health` each wrap one MCP tool call (`getJiraIssue`, `getConfluencePage`, our `db_health`), opened with the **tenant's** credentials; the arguments cannot name another tenant.
- `/db` reaches only read-only diagnostic tools on our own MCP server (the toolkit functions); no write tool exists.
- Raw live content is always shown as it came back; the LLM summary is optional, labelled, and checked for groundedness against that content.

---

## 3. Sources and tenants

### 3.1 Simulated customers

| | Tenant A | Tenant B |
|---|---|---|
| Atlassian | free Cloud site `acme-dbre.atlassian.net` (Jira + Confluence) | free Cloud site `globex-dbre.atlassian.net` |
| Google | Drive folder shared with service account `sa-acme` | folder shared with `sa-globex` |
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
    def retire_obsolete(self, tenant: Tenant, cfg: LifecycleConfig) -> list[SourceDocument]: ...  # obsolete markers + hard deletes
```

Connectors only fetch and classify; chunking, embedding, storing and cursor updates happen in `run_ingestion()` (section 2c), so every source goes through the same visible steps. `seed_full` and `sync_incremental` share `fetch` and differ only in the starting cursor. `SourceDocument` is the normalised shape every source produces:

```python
@dataclass
class SourceDocument:
    doc_id: str            # stable: "<tenant>:<source>:<native id>", e.g. "acme:jira:DBRE-104"
    tenant_id: str
    source: Literal["jira", "confluence", "gdoc"]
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
| Google Docs (Drive v3) | `files.list` in the tenant folder, `files.export` as `text/plain` or markdown | Drive **Changes API**: `changes.getStartPageToken`, then `changes.list(pageToken)` | export already text | change entry with `removed: true` or `trashed: true` |

Cursors live in `sync_state(tenant_id, source, cursor, last_run_at, last_status)`. The overlap window plus `content_hash` makes re-processing harmless (idempotent upserts).

### 3.4 Obsolete vs deleted vs stale

Three different situations, handled differently:

| State | How it is detected | What happens |
|---|---|---|
| **Obsolete** (still exists at the source, but must not be used) | standard label **`kb-obsolete`** on Jira issues and Confluence pages (queryable: JQL/CQL `labels = kb-obsolete`); Google Docs: title prefix **`[OBSOLETE]`** or moved to the tenant's `Archive` folder (Drive labels need Google Workspace, so the prefix is the portable rule) | **soft delete**: chunks get `lifecycle = obsolete` and are filtered out of retrieval; kept for audit; purged after `OBSOLETE_RETENTION_DAYS` (default 90) |
| **Deleted** (gone at the source) | webhook / Drive change, or missing in the nightly ID reconciliation | tombstone, chunks removed from the vector store at once |
| **Stale** (active but old) | `last_updated` older than `STALE_AFTER_DAYS` (730), as today | still retrieved, shown with the existing staleness warning |

Why a label and not a name marker for Jira and Confluence: labels are first-class, searchable in one query, and don't change the title people search for. The marker convention is documented for the customer's admins in `docs/source-conventions.md` (to write).

---

## 4. Chunking and embedding (separate, source-independent)

```python
chunks = chunk_documents(docs, cfg: ChunkConfig)     # chunking/strategies.py
vectors = embed_chunks(chunks, cfg: EmbeddingConfig) # embedding/embedder.py
```

**`ChunkConfig`**: `strategy` (`fixed` | `sentence` | `hierarchical`), `chunk_tokens` (128), `overlap_tokens`, `hierarchy_levels` (e.g. 512 → 128), `respect_headings` (split on markdown headings first).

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
| pgvector (Docker) / Aurora | `tenant_id` column + **row-level security**: `ALTER TABLE ... ENABLE ROW LEVEL SECURITY; CREATE POLICY tenant_isolation USING (tenant_id = current_setting('app.tenant_id'))`; the app sets `SET app.tenant_id` per connection and connects as a role without `BYPASSRLS` | the database refuses other tenants' rows even if the app has a bug; hybrid search (HNSW + GIN `tsvector`) stays hand-written SQL |
| Pinecone | one namespace per tenant and collection: `acme__dba_runbooks` | no cross-namespace queries; API key per project if stricter separation is needed |
| Qdrant (later; third standalone store per the standing requirement) | payload filter on `tenant_id` with the tenant index, or a collection per tenant | runs in Docker; native hybrid (sparse + dense) |

**Encryption.** Content and metadata columns are envelope-encrypted with the tenant's KMS key (a data key per tenant, cached in memory, rotated yearly); vectors stay plaintext because they must be searchable. Note for the security section of the README: embeddings can leak some content (embedding inversion), so the vector store itself is still tenant-isolated and access-controlled, not treated as safe because the text is encrypted.

---

## 6. Retrieval (one function, strategy as a parameter)

```python
hits = query_vector_db(tenant, query, collection=..., engine=..., store=..., embedding=..., cfg: RetrievalConfig)   # retrieval/query.py
```

**`RetrievalConfig`**
- `search_mode`: `dense` | `sparse` | `hybrid` (`alpha`)
- `context_strategy`: `chunk` | `sentence_window` | `auto_merge`
- `window` (sentences each side, for `sentence_window`), `merge_ratio` (0.5) and `levels` (2) for `auto_merge`
- `fetch_k` (over-fetch for the reranker, today 9), `top_k` (3), `token_budget` (cap on context sent to the LLM)
- `filters`: engine family (today's `filter_by_engine`), `lifecycle = active`, source, date range

Steps: search leaves → apply filters → expand (neighbours or parent merge) → dedupe overlapping text → trim to `token_budget` → return hits with the strategy recorded in metadata.

**Default and evidence.** The `ai-benchmarks/sentence-window-size` study found that at an equal token budget, windows of 1–5 sentences, 128-token chunks and 2-level auto-merging are statistically indistinguishable, single sentences are worse, and 3-level auto-merging is clearly worse under ~600 tokens. So the default is **`chunk` at 128 tokens**, with `sentence_window` and 2-level `auto_merge` as options; the choice is re-made with the eval suite on the real (longer) Jira and Confluence documents, which is where auto-merging helped in the benchmark's "whole answer spans several chunks" cases.

---

## 7. Reranking

```python
ranked = rerank_with_cross_encoder(query, hits, cfg: RerankerConfig)   # rerank/cross_encoder.py
```

`RerankerConfig`: `model` (`BAAI/bge-reranker-v2-m3`), `revision` (pinned), `top_n`, `device`, `enabled`. Same behaviour as v1: runbooks are reranked, playbooks are not (both tested models ranked them worse than vector search; `docs/rerankers-explained.md`). The reranker score is kept on each hit and logged.

---

## 8. The gate, the answers and where groundedness applies

The `RelevanceCheck` Pydantic gate stays: it decides `is_valid_db_issue`, `relevant_standard_id` and `relevant_jira_ids`. In LangChain terms it becomes `model.with_structured_output(RelevanceCheck)`; behaviour and the `triage_golden.json` evals are unchanged.

**Where can groundedness be checked?** In v1, Section 1 is printed verbatim (nothing generated, so nothing to ground) and Section 2 receives the symptom only (by design, so it has no context to be grounded in). The new flow adds one generated, grounded step:

| Output | Generated from | Groundedness check |
|---|---|---|
| Section 1: internal references (verbatim) | gate-approved records | not needed (no generation) |
| **Section 1b: grounded summary (new)** | the gate-approved records only, with citations (`[DBRE-104]`) | **yes, on every answer**, local model |
| Section 2: AI guidance (symptom only) | general knowledge | not applicable; answer relevance only |
| Section 2 with web search | cited web pages | yes, against the fetched pages (sampled) |
| `/compare <ID>` follow-up | one internal record | yes, on every answer |

**Groundedness with a cheap local model.** A claim-level checker runs after each grounded generation: split the answer into sentences, check each against the cited records, flag unsupported ones. Candidates to compare on the existing triad rows: Vectara's open hallucination model (HHEM, a small cross-encoder), MiniCheck, or a small instruction model through Ollama. The result is attached to the answer ("2 of 7 sentences not supported by the cited records") and logged as LangSmith feedback. If the score is below a threshold, the summary is replaced by "see the references above" rather than shown.

---

## 9. RAG triad: decision

**Recommendation: yes, implement all three as named evaluators, but run each where it adds information.** After the reranker and the gate, an online context-relevance check would mostly repeat what they already decided.

| Metric | Offline (pytest + LangSmith experiments on the golden set) | Online (production) |
|---|---|---|
| `context_relevance` | yes: measures retrieval + rerank + gate together, per strategy | no: the reranker score and the gate already filter; log the reranker score instead |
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
START → detect_engine → [retrieve_runbooks ∥ retrieve_playbooks] → rerank → gate
gate ── off-topic ──→ reject → END
gate → references (Section 1, verbatim) → grounded_summary (1b) → groundedness_check
     → guidance (Section 2, symptom only) → END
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
| `kb-obsolete` label → excluded from retrieval; removed label → back; deletion → gone | unit + integration |
| Chunker: neighbour and parent IDs consistent; `auto_merge` never exceeds `token_budget` | unit |
| Gate evals on `triage_golden.json` keep their thresholds | eval (`RUN_EVALS=1`) |
| Triad evaluators: accuracy on the labelled rows per judge config | eval |
| Groundedness checker catches an injected invented ticket ID or command | unit, fixed rows |

The fast unit tests stay network-free (fakes for connectors, stores and models), as in v1.

---

## 16. Proposed layout

```
dbre_agent/
  config.py
  tenancy/      tenants.py, crypto.py (KMS envelope), secrets.py
  sources/      base.py, jira.py, confluence.py, gdocs.py, convert.py (ADF/XHTML → markdown)
  ingest/       pipeline.py, sync_state.py, lifecycle.py (obsolete, delete, purge)
  chunking/     strategies.py
  embedding/    embedder.py (cache kept)
  stores/       base.py, pgvector.py, pinecone.py, qdrant.py
  retrieval/    query.py, sentence_window.py, auto_merge.py, filters.py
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
3. Two free Atlassian sites; `populate_sources.py`; Jira connector (`seed_full`, `sync_incremental`, `retire_obsolete`).
4. Confluence connector; then Google Docs.
5. Chunker with sentence and parent indexes; `query_vector_db()` strategies; strategy eval on real documents.
6. LangGraph flow with checkpointer; LangSmith tracing with tenant metadata.
7. Grounded summary + local groundedness checker; triad evaluators ported from `ai-benchmarks`.
8. LangSmith datasets, experiments, online evaluator, alerts; cost report.
9. MCP: Atlassian client tools; our MCP server with tenant-scoped auth.
10. Qdrant backend; KMS envelope encryption; deployment (E-018).

Steps 1–2 fit around the Academy courses; steps 3 onward follow the LCAE exam, as E-023 is planned in the tracker.

---

## 18. Open decisions

1. Section 1b grounded summary: add it (enables per-answer groundedness) or keep v1's "verbatim only" rule? This design assumes **add, with citations, and hide it when the check fails**.
2. Obsolete retention: purge after 90 days, or keep tombstones forever for audit?
3. Local groundedness model: HHEM vs MiniCheck vs a small Ollama model, decided by accuracy and latency on the triad rows.
4. Third vector store: Qdrant (current choice) unless target job postings name another.
5. Incremental indexing: own `sync_state`, LangChain `index()`, or both compared.
6. Webhooks need a public endpoint; until deployment, rely on polling plus nightly reconciliation.
7. Follow-up tool choice: explicit commands (`/jira`, `/confluence`, `/db`, default in this design) or LLM tool-calling (the `ALTERNATIVE (off)` block in 2d), or commands first and tool-calling as an option.
