# Multi-Table Guardrailed RAG Blueprint (`vectordb_rag_troubleshooting.py`)

A reusable engineering reference for the **Multi-Table Guardrailed RAG Troubleshooting Assistant**. It covers the architecture, core AI/database concepts, tools, a proposed production ingestion design, and the Python patterns used. The assistant runs against three interchangeable vector backends:
* Local Docker (`pgvector/pgvector:pg17`).
* AWS Aurora PostgreSQL (`verify-full` TLS + AWS Secrets Manager).
* Pinecone Serverless.

The relevance gate and synthesis run on Gemini or Claude (`--llm-provider`); embeddings always use Gemini.

Retrieval latency for the three backends is measured in the separate `ai-benchmarks` repo. Gate accuracy per LLM provider is measured by the eval suite; see [`llm-evals-guide.md`](llm-evals-guide.md).

---

## 1. High-Level Execution Flow (8 Steps)

1. **CLI Target Selection & Pre-Flight Reachability Check (`--db-target docker|aurora|pinecone`, `--llm-provider gemini|claude`):**
   * Parses `--db-target`, defaulting to `$DB_TARGET`, then `docker`.
   * Parses `--llm-provider`, defaulting to `$LLM_PROVIDER`, then `gemini`. It selects the LLM for the gate (step 6) and synthesis (step 7) only.
   * Verifies the backend is reachable: Pinecone by listing indexes; PostgreSQL by running `SELECT 1` with `connect_timeout=5`.
   * Prints a remediation command if local Docker is stopped, Aurora is paused or unreachable, `PINECONE_API_KEY` is missing, or AWS STS credentials have expired.
2. **Store Setup and Seeding (`seed.py`, checked by `verify_stores_ready`):** `seed.py --db-target <target>` initializes two collections through the backend dispatchers and loads them from `seed_data.py`: `dba_runbooks` (22 Jira-style tickets) and `dba_architecture_standards` (8 Confluence-style playbooks). At start-up the assistant only checks them: it stops on an empty store and warns on a stale one.
   * **PostgreSQL:** creates the `vector` extension, `VECTOR(768)` tables, **HNSW** cosine indexes and **GIN** full-text indexes.
   * **Pinecone:** creates a 768-dimension cosine Serverless index if missing. Each table name becomes a **namespace**.
   * Seeding is non-interactive. Without flags `seed.py` fills only empty collections; `--reset` drops and reloads both; `--check` only reports. Every record carries `SEED_FINGERPRINT` (a hash of the seed data), so a collection with older data is reported as stale, and the evals refuse to run on it. On Pinecone, `seed.py` waits until the namespace reports every record, because writes are eventually consistent.
   * Tickets embed `KEY: summary` + description + root cause + resolution; playbooks embed `ID: title` + overview + how to diagnose + implementation. Comments and pre/post-implementation steps stay in metadata and are printed in Section 1.
3. **Combined Title + Content Vectorization (`store_pg_record` / `store_pinecone_record`):**
   * Concatenates `f"{title}\n{content}"` before calling `gemini-embedding-001` (768 dimensions), so the embedding captures both error signatures in Jira subjects and root-cause details in runbook bodies.
   * Pinecone records use `jira_ref` / `standard_id` as their ID and are **upserted**. PostgreSQL rows are **inserted** with a `SERIAL` primary key.
4. **Interactive Incident Capture (`run_query`):** Prompts the engineer for a database symptom in a continuous CLI loop (`exit`/`quit`/`q` to stop).
5. **Dual-Collection Retrieval (RAG Step 1 — Retrieve):** Runs two lookups **one after the other** through `query_vector_db()`. Each lookup embeds the symptom separately.
   * **`dba_runbooks`: hybrid search (`search_type="hybrid"`, `top_k=3`).** On PostgreSQL, the score is `alpha × dense + (1 − alpha) × sparse`, with `alpha=0.5`:
     * dense = cosine similarity (`1 − (embedding <=> query)`, HNSW).
     * sparse = keyword ranking (`ts_rank_cd(..., plainto_tsquery('simple', query))`, GIN).

     Pinecone has no sparse index, so the dispatcher runs this lookup as `dense`.
   * **Engine filter (tickets and engine-specific playbooks):** `detect_engine_family()` looks for exactly one engine family in the symptom (regex on words like `MySQL`, `InnoDB`, MySQL-style `ERROR 1205 (HY000)` codes, `PostgreSQL`, `pg_*`, `MongoDB`, `Redis`). If it finds one, the lookup over-fetches 3× and `filter_by_engine()` drops tickets whose `engine` metadata names a different engine. Multi-engine tickets stay; no or several detected engines means no filter. Playbooks with an `engines` metadata list (STD-CONN-01 and STD-PERF-02 list mysql and postgres) are filtered the same way, so the performance playbook can't be offered for an Oracle or MongoDB symptom; playbooks without the list (network, backup, security) apply to any engine. It runs after retrieval, so it works the same on every backend. `ENGINE_FILTER=off` disables it.
   * **`dba_architecture_standards`: dense search (`search_type="dense"`, `top_k=3`).** Returns the 3 closest internal Confluence playbooks as candidates. With only a few broad playbooks, similarity scores sit in a narrow band (about 0.65–0.82), and the right playbook was often ranked 2nd or 3rd, so the gate chooses among the top 3 instead of accepting or rejecting only the top hit.
   * **Known limitation:** `plainto_tsquery` requires *every* query token to match. Full error messages almost never match every token, so the sparse score is usually 0 and the hybrid score is exactly half the dense score. In the 2026-12-03 benchmark this happened on all 5 queries. Switching to OR-joined tokens is on the roadmap (see Pattern C).
6. **Three-Tier Pydantic Scope & Relevance Gate (`RelevanceCheck`):** Steps 5 and 6 live in `run_retrieval_and_gate()`, which the eval suite also calls directly. It passes the symptom and raw candidates to `call_llm()` **before printing any matches to stdout**. `call_llm()` routes to `call_gemini()` (`temperature=0.0`) or `call_claude()` (Haiku 5.5 → Sonnet 5.5; `temperature` is ignored and `CLAUDE_EFFORT` sets thinking depth). The gate enforces three rules:
   * Reject off-topic queries (`is_valid_db_issue`).
   * Pick at most one of the candidate standards (`relevant_standard_id`): the one whose own text names the symptom's category, judged by the categories it lists rather than by general relatedness.
   * Filter out false-positive Jira tickets (`relevant_jira_ids`), printing `No relevant Jira IDs found.` when none pass.
7. **Two Separate Sections (RAG Steps 2 & 3 — Present & Generate):** Section 1 prints the gate-approved playbook (with its Confluence URL) and the verified Jira runbooks as stored, using `compose_internal_references()`, with no LLM involvement. Section 2 is a separate `print_llm()` call on the same provider (`temperature=0.1` on Gemini) that receives the symptom only (`build_guidance_prompt()`), so stale internal content cannot leak into it. It prints a step-by-step plan labelled as general knowledge, once complete. The response is not streamed.
8. **Follow-up Conversation (Section 3, `IncidentSession`):** After the answer, the incident stays open in a loop (`run_session()`). Free-text follow-ups go to the same provider with the conversation history (`call_llm(..., history=...)`), trimmed to `MAX_HISTORY_MESSAGES` while always keeping the first exchange. Internal records stay pinned and reach the LLM only through `/compare <ID>`, which sends one record verbatim and asks where it agrees or differs. `/search <text>` re-runs retrieval and the gate and replaces the pinned references; `/sources`, `/summary` and `/new` complete the set. The session logic never calls `input()`, so unit tests drive it with a fake LLM.
9. **Optional Allowlisted Web Search (Section 2):** With `--web-search` and the Claude provider, the first Section 2 answer is generated by `call_claude_web_search()`: the basic `web_search_20250305` server tool with `allowed_domains` (documentation sites only), `max_uses=3`, and `pause_turn` continuation. Before the call, `redact_secrets()` strips hostnames, IPs, emails, AWS account IDs, ARNs, access keys and password values from the symptom so they never reach a search engine. The system prompt treats web pages as untrusted and asks for attribution; cited URLs are collected from the response's `web_search_result_location` citations and printed under the answer, and search errors (returned inside a 200 response) are reported. Off by default.
10. **File Telemetry Logging:** Every Gemini and Claude call logs to `gemini_telemetry.log`, not stdout:
   * Generation calls: model, latency (ms) and input/output token counts. Claude calls also log the effort level and stop reason.
   * Embedding calls: model, dimensions and latency.
   * Failures: the exception type and which model the call fell back to.

---

## 2. Tools & Core Concepts Applied

| **Component / Concept** | **Implementation Details** | **Why It Matters in Production** |
|---|---|---|
| **Storage-Agnostic Dispatchers** | `create_store`, `query_store_count`, `store_record` and `query_vector_db` route on `vectordb_type`. Every backend returns hits as `{id, title, category, content, metadata, score}`. | RAG orchestration, guardrails and prompts are written once. A new backend only needs a helper module (see [`how_to_add_a_new_vector_database_in_backend.md`](how_to_add_a_new_vector_database_in_backend.md)). |
| **PostgreSQL 17 / AWS Aurora + `pgvector`** | `--db-target docker` uses `localhost:5432`. `--db-target aurora` uses `sslmode=verify-full` with `certs/global-bundle.pem`, plus a Secrets Manager password lookup cached in-process (`_AURORA_PASSWORD_CACHE`). | The same code runs on a laptop and on AWS Aurora, with no ETL. Each search opens a new connection, so cloud latency is dominated by TLS setup (~4.7s per query vs ~0.5s on Docker in the benchmark). |
| **Pinecone Serverless** | One 768-dim cosine index (`PINECONE_INDEX_NAME`) with one namespace per table. Supports metadata pre-filtering and optional `hybrid_rerank` via Gemini. | Managed vector store with no database to operate. Dense scores matched Docker pgvector to 4 decimal places in the benchmark. |
| **Hybrid Search (`HNSW` + `GIN`)** | Blends HNSW cosine similarity (`<=>`) with `'simple'` GIN full-text search (`ts_rank_cd` + `plainto_tsquery`) on PostgreSQL. | Designed to boost exact error codes and object names. Currently limited by `plainto_tsquery`'s every-token-must-match rule (see Step 5). |
| **LLM Provider Dispatch (`helper/llm.py`)** | `call_llm` routes on `provider` (`gemini` \| `claude`), each with its own model fallback list and the same return contract (text or a validated Pydantic object). | The gate and synthesis can be compared across providers with the same eval, and switching providers is a flag, not a code change. Claude has no embedding model, so vectors stay on Gemini and no re-indexing is needed. |
| **Combined `title + content` Embeddings** | Embeds `f"{title}\n{content}"` via `gemini-embedding-001` (768 dims) on every backend. | Error phrases in Jira titles (`ERROR: relation does not exist`) directly boost vector recall. |
| **Pre-Flight Health & Auth Checks** | `verify_target_available()` covers all three backends. It catches `OperationalError`, missing env vars, a missing `PINECONE_API_KEY` and expired AWS STS credentials. | Prevents silent TCP hangs and cryptic stack traces during live incident response. |
| **Three-Tier Pydantic Guardrail** | Evaluates candidates via `RelevanceCheck` (`BaseModel`) on the selected provider (Gemini at `temperature=0.0`) before displaying or injecting context. | Vector scores alone can't do this. In the benchmark, an off-topic query scored 0.6767, and a wrong-engine ticket outranked the correct one by 0.0084. |
| **Golden-Set Gate Eval (`evals/`)** | 25 labeled cases scored on scope accuracy, Jira recall, wrong-engine Jira rate, and standard precision/recall, with aggregate thresholds (`RUN_EVALS=1 pytest -s`). After each run, `evals/compare_baseline.py` prints the metrics and flipped cases against the committed baseline. | Turns gate quality into numbers per provider. On 2026-12-03 it showed Claude Haiku 5.5 dropping required playbooks (recall 75%) under a strict "ONLY if it genuinely applies" rule; rewording the rule to "within the scope the standard lists" took it to 100% with no precision loss. Both providers now pass all 6 thresholds. |

---

## 3. Populating Both Collections in Production (Proposed Design)

> **Status:** not implemented in this repo. Today both collections are seeded by `seed.py` from the hand-written records in `seed_data.py`. This section describes how a production deployment would keep them in sync with the authoritative systems of record.

### A. Continuous Jira Ingestion (`dba_runbooks`)
* **Event-Driven Webhook + Scheduled Delta Sync:** Two ways to pick up changes:
  * A Jira webhook that fires when a `DBRE` incident moves to `Resolved` / `Done`.
  * An hourly AWS Lambda / Kubernetes CronJob that queries Jira's REST API (`updated >= -1h`).
* **Upsert & Re-Embedding Pipeline:** For each changed ticket:
  * Extract fields: `issue_key` → `jira_ref`, `summary` → `title`, `description + root_cause_comment` → `content`, and `labels/engine/severity` → `metadata`.
  * Generate a fresh 768-dimension embedding of `f"{title}\n{content}"`.
  * Upsert by `jira_ref`, so updated post-mortems replace stale vectors.
* **Upserts need different work per backend:**
  * **Pinecone:** already upserts by ID (`store_pinecone_record`).
  * **PostgreSQL:** `store_pg_record()` only inserts. It needs a unique index such as `CREATE UNIQUE INDEX ON dba_runbooks ((metadata->>'jira_ref'))` and an `INSERT … ON CONFLICT … DO UPDATE`. Otherwise every re-sync adds a duplicate row.

### B. Confluence Playbook Sync (`dba_architecture_standards`)
* **Confluence REST API + Section-Level Chunking:** A scheduled sync job scans the designated DBRE Confluence spaces (`Database Connectivity`, `Performance Tuning`, `Network`, `Backup & Recovery`, `Security`). It uses each page's `version.number` / `lastUpdated` timestamp to detect changes.
* **Markdown Normalization & Metadata Grounding:** For each changed page:
  * Convert the Confluence storage XHTML to clean Markdown.
  * Split long runbooks by `##` heading into self-contained chunks, and embed each section.
  * Store `standard_id`, `owner`, `page_version` and the canonical `confluence_url` in metadata (the `JSONB` column on PostgreSQL), so answers can include clickable citations.

---

## 4. Reusable Python Blueprints

### Pattern A: Pre-Flight Target Reachability & Credential Check (`--db-target docker|aurora|pinecone`)
Validates the selected backend before the interactive loop starts:
* Pinecone: lists indexes.
* PostgreSQL: connects with a 5-second timeout and runs `SELECT 1`.
* Catches missing env vars, an unreachable database and expired AWS STS tokens.

```python
def verify_target_available(vectordb_type: str) -> None:
    """Checks whether the selected vector backend (docker, aurora, or pinecone) is reachable before running."""
    import os
    import sys
    import psycopg

    if vectordb_type == "pinecone":
        try:
            indexes = list_pinecone_indexes()
            print(f"Pinecone Serverless reachable (existing project indexes: {indexes}).")
            return
        except KeyError:
            print(
                "[ERROR] Missing PINECONE_API_KEY environment variable.\n"
                "        Add PINECONE_API_KEY to your .env file and try again.",
                file=sys.stderr,
            )
            sys.exit(1)
        except Exception as pc_err:
            print(f"[ERROR] Failed to connect to Pinecone Serverless: {pc_err}", file=sys.stderr)
            sys.exit(1)

    try:
        with build_pg_connection(register_vec=False, db_target=vectordb_type) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except KeyError as missing_env:
        print(
            f"[ERROR] Missing required environment variable {missing_env} for target '{vectordb_type}'.\n"
            f"        Export AURORA_DB_HOST and AURORA_SECRET_ARN (or check .env) and try again.",
            file=sys.stderr,
        )
        sys.exit(1)
    except psycopg.OperationalError:
        if vectordb_type == "docker":
            host = os.getenv("DB_HOST", "localhost")
            port = os.getenv("DB_PORT", "5432")
            print(
                f"[ERROR] Expected local Docker PostgreSQL ('postgres-pgvector' at {host}:{port}) is not running or unreachable.\n"
                f"        Start it with:  docker compose up -d postgres-pgvector\n"
                f"        Or use Pinecone: python vectordb_rag_troubleshooting.py --db-target pinecone",
                file=sys.stderr,
            )
        else:
            host = os.getenv("AURORA_DB_HOST", "<unset>")
            print(
                f"[ERROR] AWS Aurora PostgreSQL ({host}) is not reachable within 5s (cluster may be stopped or IP not whitelisted).\n"
                f"        Start it with:  aws rds start-db-cluster --db-cluster-identifier fde-pgvector-dev",
                file=sys.stderr,
            )
        sys.exit(1)
    except Exception as err:
        if "expired" in str(err).lower() or "credentials" in str(err).lower():
            print(
                "[ERROR] AWS STS session credentials are missing or expired.\n"
                "        Refresh your credentials with:  awsrefresh",
                file=sys.stderr,
            )
            sys.exit(1)
        raise
```

### Pattern B: Storage-Agnostic Dispatchers + Combined `title + content` Vectorization
The agent never calls a backend helper directly. Each dispatcher routes on `vectordb_type`, and every helper embeds `f"{title}\n{content}"` before storing.

```python
def store_record(
    title: str,
    content: str,
    category: str,
    metadata: dict,
    table_name: str,
    vectordb_type: str,
) -> None:
    if vectordb_type == "pinecone":
        store_pinecone_record(title, content, category, metadata, table_name=table_name)
    else:
        store_pg_record(title, content, category, metadata, table_name=table_name, db_target=vectordb_type)


def query_vector_db(
    query_text: str,
    search_type: str,
    top_k: int,
    table_name: str,
    vectordb_type: str,
) -> list[dict]:
    if vectordb_type == "pinecone":
        effective_mode = "dense" if search_type in ("dense", "sparse", "hybrid") else search_type
        return query_pinecone(query_text, search_type=effective_mode, top_k=top_k, table_name=table_name)
    return query_pg_vectors(
        query_text, search_type=search_type, top_k=top_k, table_name=table_name, db_target=vectordb_type
    )
```

The PostgreSQL storage helper (`helper/vector_database_helper_gemini.py`):

```python
def store_pg_record(
    title: str,
    content: str,
    category: str = "general",
    metadata: dict[str, Any] | None = None,
    table_name: str = "vector_objects",
    dimensions: int = 768,
    db_url: str | None = None,
    db_target: DbTarget | None = None,
) -> int:
    """Vectorizes content and stores the record + metadata in PostgreSQL, returning its new ID."""
    vector = embed_text(f"{title}\n{content}", dimensions=dimensions)
    meta_payload = Jsonb(metadata or {})

    with build_pg_connection(db_url, db_target=db_target) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {table_name} (title, category, content, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (title, category, content, meta_payload, vector),
            )
            row = cur.fetchone()
            if row is None:
                raise RuntimeError("Failed to retrieve inserted record ID.")
            new_id = int(row[0])
        conn.commit()

    logger.info(f"Stored vector object id={new_id} title='{title}' in '{table_name}'.")
    return new_id
```

### Pattern C: Hybrid Retrieval + Three-Tier Pydantic Gate (Post-Gate-Only Output)
Runs hybrid search (`top_k=3`) on `dba_runbooks` and dense search (`top_k=3`) on `dba_architecture_standards` through the dispatcher. Only candidates verified by `RelevanceCheck` are displayed. Retrieval and the gate are in `run_retrieval_and_gate()`; the printing is in `run_query()`.

```python
# run_retrieval_and_gate(symptom, vectordb_type, llm_provider)
runbook_hits = query_vector_db(
    query_text=symptom,
    search_type="hybrid",
    top_k=3,
    table_name=RUNBOOKS_TABLE,
    vectordb_type=vectordb_type,
)

standard_hits = query_vector_db(
    query_text=symptom,
    search_type="dense",
    top_k=3,
    table_name=STANDARDS_TABLE,
    vectordb_type=vectordb_type,
)

gate: RelevanceCheck = call_llm(
    prompt=gate_prompt,
    system_instruction="You are a strict technical triage gatekeeper. Reject off-topic queries and loosely related matches.",
    temperature=0.0,
    response_schema=RelevanceCheck,
    provider=llm_provider,
)

# run_query(vectordb_type, llm_provider)
if not gate.is_valid_db_issue:
    print("\nOff-topic query detected: This assistant only handles database and cloud infrastructure troubleshooting.")
    print("-" * 65)
    continue

allowed_ids = set(gate.relevant_jira_ids)
verified_jiras = [
    item for item in runbook_hits if item["metadata"].get("jira_ref") in allowed_ids
]
if verified_jiras:
    print(f"Relevant Jira IDs Found: {', '.join(gate.relevant_jira_ids)}")
else:
    print("No relevant Jira IDs found.")
```

**Roadmap (from the 2026-12-03 benchmark):**
* **Embed once, look up in parallel:** embed the symptom once and run both lookups at the same time (e.g. `ThreadPoolExecutor`). This halves embedding calls and overlaps the two lookups.
* **Pool PostgreSQL connections:** use `psycopg_pool.ConnectionPool` so Aurora doesn't pay for a new verify-full TLS connection on every search.
* ~~**Engine metadata filter**~~: done 2026-12-05 (see step 5).
* **OR-joined tokens for sparse matching:** replace `plainto_tsquery` with OR-joined tokens, e.g. `to_tsquery('simple', 'lock | wait | timeout | 1205')`, so long error messages still get a non-zero sparse score.

### Pattern D: Grounded Context Augmentation & Cited Generation (RAG Steps 2 & 3)
Combines the user's raw query with the verified records and explicit citation constraints.

```python
augmented_prompt = (
    f"Reported Database Symptom:\n{symptom}\n\n"
    f"Verified Internal Domain Playbook:\n{standard_context}\n\n"
    f"Verified Historical Jira Runbooks:\n{jira_context}\n\n"
    "Instructions:\n"
    "1. Provide clear, step-by-step diagnostic and resolution steps for the reported symptom.\n"
    "2. Cite any verified standard IDs, Confluence links, and Jira IDs provided above.\n"
    "3. Do not fabricate internal policies or ticket numbers."
)

print(call_llm(
    prompt=augmented_prompt,
    system_instruction="You are a Senior Database Reliability Engineer delivering grounded, actionable incident guidance.",
    temperature=0.1,
    provider=llm_provider,
))
```
