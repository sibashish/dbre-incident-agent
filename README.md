# DBRE Incident Agent

> **Status: started 2026-12-08, work in progress.** This repo starts from the full history of [`dbre-rag-assistant`](https://github.com/sibashish/dbre-rag-assistant) at tag `v1.0-assistant`, the hand-built guardrailed RAG assistant described below. Planned here: a checked answer after the gate (a ticket resolution check, and a document check against the database version the engineer gives, with the other relevant records listed unchecked; design in `docs/design-ingestion-retrieval-evaluation.md` section 8a), the incident flow as a LangGraph graph next to the hand-built one (same golden evals), a read-only MCP server (`search_incidents`, `run_readonly_query`, diagnostics; no write, approve or apply tools), LangSmith tracing and evaluators, and a Terraform database guardian with human approval. Until those land, everything below describes the inherited v1.0 code. The DBRE toolbox image is built from `dbre-rag-assistant`; its CI workflow is not part of this repo.

A Python and cloud-infrastructure toolkit for **multi-table guardrailed Retrieval-Augmented Generation (RAG)**. The same RAG pipeline runs against three interchangeable vector backends:

| `--db-target` | Backend | Connection |
| :--- | :--- | :--- |
| `docker` *(default)* | Local PostgreSQL 17 + `pgvector` (`docker compose`) | `POSTGRES_*` env vars, `DB_SSLMODE` |
| `aurora` | AWS Aurora PostgreSQL 16 + `pgvector` (Terraform) | Password from Secrets Manager, `sslmode=verify-full` with the RDS global CA bundle |
| `pinecone` | Pinecone Serverless (768-dim, cosine) | `PINECONE_API_KEY`; each table maps to a namespace |

The relevance gate and answer synthesis can run on **Gemini or Claude** (`--llm-provider gemini|claude`), both behind the same fallback wrapper contract. Embeddings always use Gemini (Claude has no embedding model). A golden-set **eval suite** (`evals/`) measures the gate on either provider. The repo also ships a hardened **DBRE toolbox** container image (built by GitHub Actions in `dbre-rag-assistant`), and a Kubernetes pod manifest for running it on EKS.

## Architecture

### How a question is answered

```mermaid
flowchart LR
    Q[Symptom] --> E["Embed<br/>gemini-embedding-001<br/>(cached)"]
    E --> S["Search<br/>tickets: hybrid<br/>playbooks: vector"]
    S --> F["Engine filter<br/>rules, no model"]
    F --> R["Rerank tickets 9 → 3<br/>local cross-encoder"]
    R --> G{"LLM gate<br/>in scope?<br/>which playbook?<br/>which tickets?"}
    G -->|off-topic| X[Rejected]
    G -->|approved IDs| S1["Section 1<br/>records verbatim<br/>+ staleness warnings"]
    G -->|in scope: symptom only| S2["Section 2<br/>AI guidance<br/>labelled unverified"]
    S1 --> S3["Section 3<br/>follow-up conversation"]
    S2 --> S3
```

Two LLM calls per question: the gate, and Section 2. Section 2 never sees the internal records, so a stale runbook can't leak into the advice; a record reaches the model only through `/compare <ID>`.

### Reranker vs relevance gate

Both check the retrieved documents against the question, before any answer exists. Neither checks an answer.

| | Cross-encoder (reranker) | `RelevanceCheck` (gate) |
|---|---|---|
| Model | Local open-source model (`BAAI/bge-reranker-v2-m3`), not an LLM | Outside LLM (Gemini or Claude) |
| Input | One pair at a time: symptom plus one document | The symptom plus all candidates together |
| Output | A relevance score per document, used to reorder | A decision: valid DB issue or not, which one playbook, which tickets to keep |
| Job | Rank: the best candidates come first | Filter and reject: drops false positives and off-topic questions |
| Cost | Free and fast | An API call that costs money |

The reranker orders the candidates; the gate decides which of them to use, or none. Checking an answer against its sources (a groundedness check) is a different step, after the answer is written, and is not built yet.

### Components and backends

```mermaid
flowchart TD
    U[User: database incident symptom] --> CLI["vectordb_rag_troubleshooting.py<br/>--db-target docker | aurora | pinecone<br/>--llm-provider gemini | claude"]

    CLI --> DISP{"Adapter dispatchers<br/>create_store · query_store_count<br/>store_record · query_vector_db"}

    DISP -->|docker| PGH["helper/vector_database_helper_gemini.py"]
    DISP -->|aurora| PGH
    DISP -->|pinecone| PCH["helper/pinecone_vectordb_helper.py"]

    subgraph Local["Local Docker · PostgreSQL 17"]
        D1[(kb_tickets)]
        D2[(kb_documents)]
    end
    subgraph AWS["AWS Aurora PostgreSQL 16 · verify-full TLS"]
        A1[(kb_tickets)]
        A2[(kb_documents)]
        SM[Secrets Manager<br/>master password]
    end
    subgraph PC["Pinecone Serverless · dbre-knowledge-base"]
        P1[(namespace: kb_tickets)]
        P2[(namespace: kb_documents)]
    end

    PGH -->|HNSW cosine + GIN full-text| Local
    PGH -->|HNSW cosine + GIN full-text| AWS
    PCH -->|dense cosine + metadata filter| PC

    DISP --> HITS["Unified hits<br/>{id, title, category, content, metadata, score}"]
    HITS --> FILT["Engine filter<br/>detect_engine_family · filter_by_engine"]
    FILT --> RR["Cross-encoder rerank, tickets only<br/>helper/reranker_helper.py · bge-reranker-v2-m3"]
    RR --> GATE{"RelevanceCheck gate (Pydantic)<br/>is_valid_db_issue · relevant_standard_id · relevant_jira_ids"}
    GATE -->|off-topic| REJ[Reject query]
    GATE -->|verified context| SEC1[Section 1: internal references<br/>playbook + tickets shown verbatim]
    GATE -->|symptom only| SEC2[Section 2: AI guidance<br/>general knowledge, labelled unverified]
    SEC2 --> SEC3[Section 3: follow-up conversation<br/>/sources /search /compare /summary /new]

    LLM{{"helper/llm.py<br/>call_llm<br/>provider = --llm-provider / LLM_PROVIDER"}}
    GEM{{"helper/gemini_helper.py<br/>call_gemini · embed_text<br/>model fallback · 15s timeout"}}
    CLA{{"helper/claude_helper.py<br/>call_claude<br/>Haiku 5.5 → Sonnet 5.5 fallback"}}
    GATE -.-> LLM
    SEC2 -.-> LLM
    LLM -.gemini.-> GEM
    LLM -.claude.-> CLA
    PGH -.embeddings / rerank.-> GEM
    PCH -.embeddings / rerank.-> GEM
    GEM -.telemetry.-> LOG[(gemini_telemetry.log)]
    CLA -.telemetry.-> LOG
```

### RAG Pipeline (`vectordb_rag_troubleshooting.py`)
1. **Retrieve from two collections:**
   - A `hybrid` search over `kb_tickets` (past Jira fixes such as `DBRE-104`, with `jira_ref`, `engine`, `severity`, `status` and `last_updated` metadata), top 3 results. If the symptom names one database engine (for example `MySQL`, `InnoDB`, `ERROR 1205 (HY000)`, `PostgreSQL`, `pg_wal`), tickets for other engines are dropped first, so a MySQL error can't be matched to a PostgreSQL fix. Multi-engine tickets always stay; `ENGINE_FILTER=off` turns this off.
   - A `dense` search over `kb_documents` (domain playbooks such as `STD-CONN-01`, with `standard_id`, `owner`, `last_updated` and `confluence_url` metadata), top 3 results. Playbook similarity scores sit in a narrow band, so the right playbook is often not the top hit; the gate picks at most one.
2. **Three-tier Pydantic gate (`RelevanceCheck`)**, on the selected LLM provider (Gemini at `temperature=0.0`; Claude at `CLAUDE_EFFORT`, since current Claude models don't accept `temperature`):
   - `is_valid_db_issue`: rejects off-topic prompts before any context is injected.
   - `relevant_standard_id`: picks the one candidate playbook whose own text names the symptom's category, or none. It judges by the categories a playbook lists, not by general relatedness.
   - `relevant_jira_ids`: drops Jira tickets that matched by similarity but don't fit the symptom.
3. **Two separate sections, never blended:**
   - **Section 1, internal references:** the gate-approved playbook and tickets printed as stored (ID, title, link, metadata and the excerpt verbatim). The LLM does not rewrite them, so an obsolete runbook looks obsolete. It also warns about tickets that are still open and records not updated for about two years (`display.stale_after_days`). If nothing matched, it says `No matching ticket or runbook found.`
   - **Section 2, AI guidance:** a separate LLM call that receives the symptom only, with no internal documents, labelled as general knowledge that is not verified against internal sources. The two views are independent, so you can compare them.
4. **Section 3, follow-up conversation:** the incident stays open. Ask follow-up questions (the AI keeps the conversation), or use a command:

   | Command | What it does |
   | :--- | :--- |
   | `/sources` | Show Section 1 again |
   | `/search <text>` | Run a new search and gate, for example on a new error you found; replaces the references |
   | `/compare <ID>` | Send one internal record (ticket or playbook) to the AI on purpose and ask where it agrees or differs with its advice |
   | `/summary` | Summarise the incident for a ticket or postmortem |
   | `/new` | Start a new incident |
   | `exit` | Quit |

   Internal records reach the AI only through `/compare`, so Section 2 stays independent unless you ask.
5. **Optional web search for Section 2** (`--llm-provider claude --web-search`, off by default): the AI may search an allowlist of documentation sites (PostgreSQL, MySQL, MariaDB, AWS, Google Cloud, Microsoft, Percona docs and DBA Stack Exchange; override with `WEB_SEARCH_DOMAINS`) and lists the URLs it cited. Hostnames, IPs, emails, account IDs, ARNs, keys and passwords are redacted from the symptom before any search, web content is treated as untrusted, and searches are capped at 3 per answer ($10 per 1,000 searches on top of tokens). Claude only: Gemini's search grounding can't be limited to an allowlist.

The stores are filled by `seed.py`, not by the assistant (see [Seeding the stores](#seeding-the-stores-seedpy)). At start-up, `verify_stores_ready()` stops if a store is empty and warns if it holds older seed data. Before anything runs, `verify_target_available()` checks the chosen backend and prints a specific fix if it is down (container not running, Aurora cluster stopped, expired STS credentials, missing API key).

### Helper Modules (`helper/`)
* **`llm.py`**: `call_llm()` routes the gate and synthesis to Gemini or Claude. The provider comes from the `provider` argument, then `LLM_PROVIDER`, then defaults to `gemini`. Same adapter idea as the vector-backend dispatchers.
* **`claude_helper.py`**
  - `call_claude()` has the same contract as `call_gemini()`: text, or a validated Pydantic object via `response_schema=` (uses `messages.parse`).
  - Tries `claude-haiku-5-5`, then `claude-sonnet-5-5` on an error, a refusal, or truncated output.
  - `temperature` is accepted but ignored; `CLAUDE_EFFORT` (`low`…`max`, default `low`) controls thinking depth and cost.
  - Logs model, latency, tokens, effort and stop reason to the same `gemini_telemetry.log`.
* **`gemini_helper.py`**
  - `call_gemini()` tries text models in order: `gemini-3.8-flash` → `gemini-3.5-flash` → `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite`. Each call has a 15-second timeout. Set `GEMINI_MODEL` to pin one model with no fallback (the eval suite pins `gemini-3.5-flash-lite`); a pinned model retries itself on rate limits and server errors (waits of 2, 5, 10 and 20 seconds), since the free tier allows about 15 requests a minute.
  - `embed_text()` uses `gemini-embedding-001` only (768 dimensions) and retries the same model on rate limits (429) and server errors, waiting 2, 5, 10 and 20 seconds. It never falls back to another embedding model, because vectors from different models can't be compared.
  - Embeddings are cached on disk in `.cache/embeddings.sqlite3` (gitignored), keyed by model, dimensions, task type and text. Repeat eval runs and re-seeding make no embedding API calls; the Gemini free tier allows 1,000 embedding requests per day. Set `EMBEDDING_CACHE=off` to disable.
  - Pass `response_schema=` to get validated Pydantic output.
  - Model, latency and token counts are logged to `gemini_telemetry.log`.
* **`vector_database_helper_gemini.py`**
  - `build_pg_connection()` connects to Docker or Aurora. Aurora uses a password fetched from Secrets Manager (and cached) plus verify-full TLS.
  - `create_vector_table()` runs `CREATE EXTENSION vector` and builds an HNSW (`vector_cosine_ops`, `m=16`, `ef_construction=64`) index and a GIN `to_tsvector('simple', …)` index.
  - Also provides `store_pg_record()`, `query_pg_record()`, and `query_pg_vectors()` with four modes:
    - `dense`: cosine similarity with `<=>`.
    - `sparse`: keyword ranking with `ts_rank_cd`.
    - `hybrid`: a weighted blend of the two, controlled by `alpha`.
    - `hybrid_rerank`: hybrid candidates reranked by Gemini (always Gemini, regardless of `--llm-provider`).
* **`pinecone_vectordb_helper.py`**
  - The four adapter functions: `create_pinecone_store`, `query_pinecone_count`, `store_pinecone_record`, `query_pinecone`.
  - Index lifecycle: create, describe, configure and drop.
  - Records: batch upsert, fetch, metadata update, delete, and namespace drop.
  - Record IDs are deterministic: the `jira_ref` or `standard_id` value.
  - Pinecone has no sparse index here, so the RAG dispatcher runs `sparse` and `hybrid` queries as `dense`.

To plug in another vector database (Qdrant, Weaviate, OpenSearch, …), see [`docs/how_to_add_a_new_vector_database_in_backend.md`](docs/how_to_add_a_new_vector_database_in_backend.md).

## Retrieval Benchmark

The 3-way retrieval benchmark (Docker pgvector, AWS Aurora and Pinecone) moved to the separate `ai-benchmarks` repo (`vectordb-speed/`). It is self-contained, and the 2026-12-03 results are kept there.

**Results of the 2026-12-03 run** (5 queries x 3 runs each, from a laptop; one runbook search plus one dense playbook search per run; the runbook search is hybrid, and dense on Pinecone):

| Backend | Setup | Mean latency (ms) | Slowest of 3 runs (ms) |
| :--- | :--- | ---: | ---: |
| `docker` | Local PostgreSQL 17 + pgvector | 531.3 | 773.4 |
| `pinecone` | Serverless, `aws/us-east-1` | 1384.7 | 2007.8 |
| `aurora` | Aurora PostgreSQL, `db.t4g.medium`, `us-east-1`, `verify-full` TLS, no connection pooling | 4731.6 | 4966.6 |

All three backends returned the same top ticket and the same top playbook for every query. Their similarity scores are on different scales, so compare which document ranks first, not the numbers.

These latencies include one Gemini embedding call per search and no connection pooling, and the laptop sits far from the cloud backends, so they show relative order, not database speed. The `ai-benchmarks` version warms the embedding cache first, so its numbers are not comparable with these.

## Gate Evals (`evals/`)

`evals/test_triage_gate.py` runs 61 golden cases from `evals/triage_golden.json` through retrieval and the `RelevanceCheck` gate and checks aggregate thresholds. The cases cover paraphrases, the benchmark queries, MySQL-vs-PostgreSQL traps, engines with no runbook, and off-topic prompts, plus 16 held-out `hold2-*` cases (added 2026-12-06) that are never used to tune the prompt and 14 `seed-*` cases for the richer seed data (E-020). The stores must be seeded with the current `seed_data.py` first (`python seed.py --db-target <target> --reset`); the eval refuses to run otherwise. The eval prints their metrics separately. The 6 earlier `hold-*` cases are retired as held-out because they informed the E-006/E-007 prompt; they stay in the set as ordinary cases. See the [evals guide](docs/llm-evals-guide.md) for details.

```bash
pytest                                       # unit tests only, ~1 s, no API calls
RUN_EVALS=1 pytest -s                        # Gemini gate, docker backend
RUN_EVALS=1 LLM_PROVIDER=claude pytest -s    # Claude gate
```

**Which committed baselines are current (checked 2026-12-15).** The seed data changed on 2026-12-06 (E-020, seed fingerprint `b55aab62c421`). Four results files were produced on that seed: `latest-docker-claude.json`, `latest-docker-claude-norerank.json`, `latest-pinecone-claude.json` and, since 2026-12-15, the Gemini `latest-docker.json` (61 cases, after refactor step 3: retrieval identical to the pre-refactor Gemini run on all 61 cases, one playbook flip; scope 98.4%, Jira recall 100%, forbidden 0%, standard precision 89.6%). The other Gemini files (`latest-docker-norerank.json`, `latest-pinecone.json`, `latest-aurora.json`) and `latest-aurora-claude.json` predate it and carry no fingerprint, so treat them as stale until they are re-run (Gemini one run a day on the free tier; Aurora needs the cluster started and `seed.py --db-target aurora --reset`). The tables below are the historical record of those runs.

**Docker baselines (2026-12-06, 47 cases including 16 held-out, engine filter on, gate prompt with the E-006/E-007 changes, Gemini pinned to `gemini-3.5-flash-lite`).** Gemini shows 2 runs (a third hit the free-tier daily quota); Claude shows 3 runs. The committed `evals/results/latest-docker.json` is the second Gemini run, `latest-docker-claude.json` the third Claude run:

| Metric | Threshold | Gemini flash-lite (2 runs) | Claude Haiku 5.5 (3 runs) | Held-out subset: Gemini / Claude |
| :--- | :--- | ---: | ---: | ---: |
| Scope accuracy | ≥ 95% | 97.9%, 97.9% | 97.9%, 100%, 100% | 100% / 100% |
| Jira recall | ≥ 80% | 100% | 100% | 100% / 100% |
| Wrong-engine ticket shown | ≤ 10% | 0% | 0% | 0% / 0% |
| Standard precision | ≥ 80% | 84.4%, 87.1% | 95.8%, 88.0%, 100% | 75% / 90–100% |
| Standard recall | ≥ 70% | 100% | 100% | 100% / 100% |
| Playbook attached (info) | | 82.0%, 79.5% | 61.5%, 62.5%, 55.0% | 85.7% / 71.4% |
| Tests passed | | 6 / 6 in both runs | 6 / 6 in all 3 runs | |

After the E-014 label fix (`hold2-hnsw`, see `docs/llm-evals-guide.md`), one more run each, and these are now the committed `latest-docker.json` and `latest-docker-claude.json`: Gemini scope 100%, standard precision 87.5% (held-out 83.3%), attached 80.0%; Claude 100% on every gated metric including held-out playbooks, attached 57.5%. Gemini's remaining wrong playbooks are `norun-mongo`, `norun-redis` and `hold2-oracle` (E-007b) and `hold2-mysql-blocked`.

- **Retrieval, the engine filter and the gate's ticket and scope decisions generalize:** on the 16 unseen held-out cases, both providers got scope and tickets 100% right.
- **Playbooks are the weak spot.** On the held-out cases Gemini attached a wrong playbook in the same 3 cases in both runs: the performance playbook for an Oracle `ORA-01555` question (engine-specific playbook on another engine; now removed before the gate by the playbook engine filter, E-007b), the security playbook for a MySQL "host is blocked" connection error, and the performance playbook for a slow pgvector index build. Claude made only the last one; that label was too strict and was fixed (E-014, see `docs/llm-evals-guide.md`).
- **Still open on the older cases:** Gemini rejects the Kubernetes question as off-topic in both runs (Claude did once too) and still attaches the performance playbook to MongoDB.
- **History:** the E-006/E-007 gate prompt change and its 3-run A/B test are in the evals guide.
- **The bge reranker no longer adds measurable value (E-012, Claude, 3 runs each).** With the engine filter on, ranking is already perfect without it (expected ticket first 100%, wrong-engine ticket first 0%), and gate metrics with the reranker (scope 100%, playbook precision 95.5–95.8%) sit inside the no-reranker spread. The filter now delivers the wins the reranker used to (see `docs/rerankers-explained.md`); the reranker still costs about 0.5 s per query and a 2 GB model. The Gemini side of this comparison is still to run. **Superseded on 2026-12-06:** on the 22-ticket data (E-020) the reranker fixed a near-duplicate ordering (expected ticket first 97.1% → 100%) and is now on by default; see `docs/rerankers-explained.md` section 4.
- **Pinecone matches Docker (E-011, Claude, 1 run on 47 cases):** every threshold passes, scope 100%, ticket recall 100%, playbook precision 95.5%. Pinecone on Gemini and Aurora on the 47-case set are still to run.
- **Both providers vary between identical runs.** Expect 2–3 cases to move between runs; judge prompt changes on several runs, not one.

**Previous baselines (2026-12-03, 25 cases, top-3 playbook retrieval).** Pinecone and Aurora results files are still these; Docker was re-run on the 31-case set above:

| Metric | Threshold | Gemini Docker | Gemini Pinecone | Gemini Aurora | Claude Haiku 5.5 (all 3 backends) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Scope accuracy | ≥ 95% | 96% | 96% | 96% | 100% |
| Jira recall | ≥ 80% | 100% | 100% | 100% | 100% |
| Wrong-engine ticket shown | ≤ 10% | 0% | 0% | 0% | 0% |
| Standard precision | ≥ 80% | 88.2% | 88.2% | 82.4% | 100% |
| Standard recall | ≥ 70% | 100% | 100% | 100% | 100% |
| Playbook attached (info) | | 89% | 89% | 89% | 45% |
| Tests passed | | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |

- **Top-3 playbook retrieval.** The standards search now returns 3 candidates and the gate picks one or none. Playbook similarity scores sit in a narrow band, and the right playbook was ranked 2nd or 3rd for queries like "too many clients" and "connection slots reserved". Before this change, a Gemini run on Pinecone failed standard precision (78.6%).
- **Gemini over-attaches.** With 3 candidates it attaches a playbook to almost every valid query, and in every run it wrongly gives the performance playbook to a pg_wal disk-space query and a playbook to a MongoDB query. Claude attaches only when the playbook's scope fits. All Gemini calls in these runs were answered by its fallback models (`gemini-3.5-flash-lite`, a few `gemini-3.1-flash-lite`).
- **Aurora's playbook embeddings differ slightly from Docker's and Pinecone's** (same text, cosine similarity about 0.98 between copies), so near-tied playbooks rank in a different order there. That explains Gemini's lower precision on Aurora. Ticket retrieval is identical on all three backends.

**History: one gate-prompt change (docker backend, top-1 playbook retrieval):**

| Metric | Threshold | Gemini before | Gemini after | Claude Haiku 5.5 before | Claude Haiku 5.5 after |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Scope accuracy | ≥ 95% | 96% | 96% | 100% | 100% |
| Jira recall | ≥ 80% | 100% | 100% | 100% | 100% |
| Wrong-engine ticket shown | ≤ 10% | **16.7% ❌** | 0% * | 0% | 0% |
| Standard precision | ≥ 80% | **78.6% ❌** | 91.7% | 100% | 100% |
| Standard recall | ≥ 70% | 100% | 100% | 75% | **100%** |
| Tests passed | | 4 / 6 | **6 / 6** | 6 / 6 | **6 / 6** |
| Time / cost for 25 cases | | ~7 min / free tier | ~3 min / free tier | ~1 min / $0.006 | ~1 min / < $0.01 |

"Before" is the original gate prompt; "after" tells the gate to attach a playbook whenever the symptom is within the scope the playbook lists. Both columns are scored with the same labels. Claude results are at effort `medium`; at `low` its recall went from 88% to 100%, with all thresholds passing in both runs.

- **The prompt change fixed Claude's playbook recall** (75% → 100%) without any loss of precision.
- **\* Gemini's wrong-engine fix is probably luck, not the prompt.** The change didn't touch the Jira rule, and in both Gemini runs every gate call was answered by the fallback model `gemini-3.5-flash-lite`, because the primary models returned errors. A single case (MySQL `ERROR 1146` shown the PostgreSQL ticket DBRE-184) flips this metric between 0% and 16.7%. Repeat runs are needed before claiming a fix; the engine metadata filter on the roadmap is the structural fix.
- **Gemini still over-attaches playbooks**, e.g. the performance playbook for a "too many clients" error.

After the metrics report, each run prints a comparison with the committed baseline (`evals/compare_baseline.py`): per-metric bars, the change, threshold status, and every case that flipped. The baseline is the committed version of each results file in `evals/results/`; the guide explains when to update it.

Details, the full metric list and step-by-step run instructions are in [`docs/llm-evals-guide.md`](docs/llm-evals-guide.md).

## Repository Structure

```text
dbre-incident-agent/
├── vectordb_rag_troubleshooting.py   # Multi-table guardrailed RAG agent + backend dispatchers (--db-target)
├── seed.py                           # Non-interactive seeding per backend (--reset, --check)
├── seed_data.py                      # 22 Jira-style tickets + 8 Confluence-style playbooks, and their fingerprint
├── helper/
│   ├── llm.py                           # Provider dispatcher: call_llm (gemini | claude)
│   ├── gemini_helper.py                 # Gemini LLM + embedding client with fallback & telemetry
│   ├── claude_helper.py                 # Claude LLM client (Haiku → Sonnet fallback, structured output)
│   ├── reranker_helper.py               # Optional bge cross-encoder reranker for Jira candidates
│   ├── vector_database_helper_gemini.py # pgvector (Docker/Aurora) setup, CRUD & 4-mode search
│   └── pinecone_vectordb_helper.py      # Pinecone Serverless adapter, lifecycle & CRUD
├── tests/                            # Fast unit tests (fake LLM): follow-up session, engine filter, staleness, seed data
├── evals/                            # Golden-set gate eval (triage_golden.json, test_triage_gate.py, compare_baseline.py, results/)
├── pytest.ini                        # Adds repo root to the import path; runs tests/ and evals/
├── docker-compose.yml                # postgres-pgvector (pg17) + dbre-toolbox (profile: tools)
├── docker/dbre-toolbox/              # Hardened DBRE toolbox image + Aurora TLS connectivity check
├── k8s/dbre-ops-pod.yaml             # EKS pod running the toolbox under an IRSA service account
├── terraform/
│   ├── modules/aurora-pgvector/      # Aurora cluster, subnet group, SG, parameter group
│   └── environments/dev/             # Dev env: S3 remote state, assume-role, FinOps tags
├── certs/global-bundle.pem           # AWS RDS global CA bundle (verify-full TLS)
├── docs/                             # Runbooks & architecture guides
├── requirements.txt
└── .env.example
```

## Quickstart

### 1. Environment
```bash
git clone https://github.com/sibashish/dbre-incident-agent.git
cd dbre-incident-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-reranker.txt   # the reranker is on by default (~2 GB model on first use); skip the second file to run without it

cp .env.example .env   # set GEMINI_API_KEY, POSTGRES_PASSWORD, and (optionally) ANTHROPIC_API_KEY / PINECONE_API_KEY / AURORA_* vars
```

### 2. Run the RAG Agent Against Any Backend
```bash
# Local Docker pgvector (default)
docker compose up -d postgres-pgvector
python seed.py --db-target docker                 # once per backend, and with --reset after editing seed_data.py
python vectordb_rag_troubleshooting.py --db-target docker

# AWS Aurora (requires AURORA_DB_HOST, AURORA_SECRET_ARN and valid AWS credentials)
python seed.py --db-target aurora
python vectordb_rag_troubleshooting.py --db-target aurora

# Pinecone Serverless (requires PINECONE_API_KEY)
python seed.py --db-target pinecone
python vectordb_rag_troubleshooting.py --db-target pinecone
```
You can also set the target with the `DB_TARGET` env var instead of `--db-target`.

To run the gate and synthesis on Claude instead of Gemini (requires `ANTHROPIC_API_KEY`; embeddings stay on Gemini):
```bash
python vectordb_rag_troubleshooting.py --db-target docker --llm-provider claude   # or set LLM_PROVIDER=claude

# Tickets are reranked by a local cross-encoder before the gate (on by default); to skip it:
python vectordb_rag_troubleshooting.py --db-target docker --reranker off           # or set RERANKER=off
```

### 3. Other Workflows
```bash
RUN_EVALS=1 pytest -s               # Gate eval (add LLM_PROVIDER=claude or EVAL_DB_TARGET=pinecone)

tail -f gemini_telemetry.log        # LLM/embedding telemetry (kept off stdout)
```

### Settings

Behaviour settings (backend, LLM provider, retrieval sizes, engine filter, reranker, gate implementation, web search, staleness, history length) live in [`config/default.yaml`](config/default.yaml). Override them with the environment variables below or on the command line (`--set section.key=value`). Secrets and connection details stay in `.env`.

### Environment Variables

| Variable | Used by |
| :--- | :--- |
| `GEMINI_API_KEY`, `GEMINI_LOG_FILE` | All Gemini calls; the log file also receives Claude telemetry |
| `ANTHROPIC_API_KEY`, `LLM_PROVIDER`, `CLAUDE_EFFORT` | Claude calls; default LLM provider (`gemini`); Claude effort (`low`) |
| `RUN_EVALS`, `EVAL_DB_TARGET` | Enable the eval suite; its vector backend (`docker`) |
| `GEMINI_MODEL` | Pin one Gemini model, no fallback (evals default to `gemini-3.5-flash-lite`) |
| `RERANKER`, `RERANKER_MODEL`, `RERANKER_REVISION`, `RERANK_FETCH_K`, `HF_HUB_OFFLINE` | Cross-encoder for Jira candidates (`bge` by default = `BAAI/bge-reranker-v2-m3`, pinned revision, 9 candidates reranked to 3; `off` skips it; skipped automatically if `sentence-transformers` isn't installed); `HF_HUB_OFFLINE=1` skips the Hub check once cached |
| `EMBEDDING_CACHE` | Embedding cache file (`.cache/embeddings.sqlite3`), or `off` |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `DB_HOST`, `DB_PORT`, `DB_SSLMODE` (or `DATABASE_URL`) | `docker` target |
| `AURORA_DB_HOST`, `AURORA_SECRET_ARN`, `AURORA_DB_PORT`, `AURORA_DB_NAME`, `AURORA_DB_USER`, `AURORA_SSL_ROOT_CERT`, `AWS_REGION` | `aurora` target |
| `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `PINECONE_CLOUD`, `PINECONE_REGION` | `pinecone` target |
| `DB_TARGET`, `DB_CONNECT_TIMEOUT` | Default backend; Postgres connect timeout (5s) |

## Seeding the stores (`seed.py`)

`seed_data.py` holds the sample data, written like real Jira tickets and Confluence pages but invented for the demo (links use the reserved `.example` domain):

- **22 tickets** (`TICKETS`): key, summary, description, root cause, resolution, comments, status and resolution status, engine, severity, created and updated dates, components.
- **8 playbooks** (`PLAYBOOKS`): overview, how to diagnose, pre-implementation, implementation, post-implementation, escalation, owner, last updated, and `engines` for engine-specific ones. Connectivity, performance, network, backup and security, plus storage and capacity, schema changes and version upgrades.

Only `content` is embedded and shown to the gate: `KEY: summary` with description, root cause and resolution for tickets; `ID: title` with overview, how to diagnose and implementation for playbooks. Comments and the pre/post-implementation steps are kept in metadata and printed in Section 1.

```bash
python seed.py --db-target docker             # seed empty stores; report stale ones (exit 1)
python seed.py --db-target docker --reset     # drop both stores and seed them again (after editing seed_data.py)
python seed.py --db-target docker --check     # report only: empty / stale / current
```

Every record carries the data's fingerprint (`SEED_FINGERPRINT`, a hash of all records). A store is **stale** when its record count or fingerprint differs from `seed_data.py`. The assistant warns about a stale store, and the evals refuse to run on one, so results always match the data you're reading. Re-embedding costs one Gemini embedding call per changed record; unchanged text comes from the embedding cache.

To add your own record by hand, call the dispatcher directly (the store then reports stale until you add it to `seed_data.py` and re-seed):
```python
from vectordb_rag_troubleshooting import STANDARDS_TABLE, store_record

store_record(
    title="Aurora PostgreSQL Logical Replication Cutover Guide",
    content="STD-REPL-09: Aurora PostgreSQL Logical Replication Cutover Guide\nOverview: Verify wal_level=logical, monitor pg_stat_replication lag, and validate sequence sync before cutover.",
    category="Replication",
    metadata={"standard_id": "STD-REPL-09", "owner": "Core DBRE", "confluence_url": "https://confluence.internal.example/display/DBRE/STD-REPL-09"},
    table_name=STANDARDS_TABLE,
    vectordb_type="docker",  # or "aurora" / "pinecone"
)
```

## Infrastructure

### AWS Aurora PostgreSQL via Terraform (`terraform/`)
The `aurora-pgvector` module provisions:
- An Aurora PostgreSQL cluster (`16.15` by default) named `fde-pgvector-<env>`. The master password is managed in Secrets Manager and storage is encrypted.
- A DB subnet group.
- A security group that opens TCP 5432 only to `allowed_cidr_blocks`.
- A cluster parameter group with `rds.force_ssl=1` and a 64 MB `work_mem` for vector operations.

`ignore_changes` on `engine_version` stops Terraform from trying to undo AWS's automatic minor-version upgrades.

The `dev` environment:
- Keeps state in an S3 backend (with `use_lockfile`).
- Runs as `TerraformDeployRole` through `assume_role`.
- Applies FinOps `default_tags` (Project, Environment, CostCenter, Owner, ManagedBy) to every resource.
- Uses a single public `db.t4g.medium` writer in the default VPC.

```bash
cd terraform/environments/dev
terraform init -backend-config="bucket=$TF_STATE_BUCKET"
terraform apply -var="assume_role_arn=$TF_ROLE_ARN" -var="my_ip_cidr=$MY_IP_CIDR"
terraform output   # writer_endpoint → AURORA_DB_HOST, master_secret_arn → AURORA_SECRET_ARN

# Pause compute between sessions
aws rds stop-db-cluster  --db-cluster-identifier fde-pgvector-dev
aws rds start-db-cluster --db-cluster-identifier fde-pgvector-dev
```
On first connect, `create_vector_table()` creates the `vector` extension and the indexes.

### DBRE Toolbox Image (`docker/dbre-toolbox/`)
A `python:3.12-slim-bookworm` image containing:
- `psql`, `mysql`, AWS CLI v2 and `jq`.
- `boto3`, `psycopg` and `pymysql`.
- The RDS global CA bundle, with `PGSSLMODE=verify-full` set.

It runs as the non-root user `dbre` (UID 1000). The default command, `db_connect_check.py`, fetches the Aurora password from Secrets Manager and reports the server version and TLS version.
```bash
docker compose --profile tools run --rm dbre-toolbox   # uses ~/.aws read-only; DB_HOST → postgres-pgvector
```

### CI/CD (`.github/workflows/build-dbre-toolbox.yml`)

This workflow lives in [`dbre-rag-assistant`](https://github.com/sibashish/dbre-rag-assistant), which builds and pushes the image; it is not part of this repo.
**Triggers:**
- A push to `main` that touches `docker/dbre-toolbox/**`, the CA bundle or the workflow file.
- A weekly cron (Mondays 06:00 UTC). This run uses `no-cache` so base-OS security patches get picked up.
- Manual dispatch.

**Pipeline:**
1. Build a local test image.
2. Smoke-test it: runs as non-root, the CLI binaries work, the CA bundle is present, and `db_connect_check.py` passes.
3. Push a multi-arch (`amd64` + `arm64`) image to Docker Hub tagged `latest` and `sha-<commit>`.

Requires the `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` secrets.

### Kubernetes (`k8s/dbre-ops-pod.yaml`)
Creates the `database-ops` namespace, an IRSA-annotated `dbre-ops-sa` service account (`DBREOpsPodRole`), and a long-running `dbre-ops-toolbox` pod. The pod has a non-root security context, CPU and memory limits, and the Aurora env vars. Substitute `${AWS_ACCOUNT_ID}`, `${AURORA_DB_HOST}` and `${AURORA_SECRET_ARN}` before applying:
```bash
envsubst < k8s/dbre-ops-pod.yaml | kubectl apply -f -
kubectl exec -it -n database-ops dbre-ops-toolbox -- python3 /opt/dbre/db_connect_check.py
```

## Documentation

| Guide | Topic |
| :--- | :--- |
| [`rag-architecture-blueprint.md`](docs/rag-architecture-blueprint.md) | RAG architecture design |
| [`design-ingestion-retrieval-evaluation.md`](docs/design-ingestion-retrieval-evaluation.md) | Design for the agent: real-source incremental ingestion, two-tenant isolation, per-category retrieval, evaluation, LangGraph, MCP and the web UI |
| [`llm-evals-guide.md`](docs/llm-evals-guide.md) | How this repo's gate eval works, the lessons learned, and how to run it step by step |
| [`rerankers-explained.md`](docs/rerankers-explained.md) | the bge cross-encoder for Jira candidates (design, results, Hugging Face setup), and other accuracy techniques |
| [`claude_code_cheatsheet.md`](docs/claude_code_cheatsheet.md) | Claude Code setup, commands, techniques, parallel work, MCP and GitHub |
| [`how_to_add_a_new_vector_database_in_backend.md`](docs/how_to_add_a_new_vector_database_in_backend.md) | Adapter pattern for new vector backends |
| [`terraform-aurora-pgvector-runbook.md`](docs/terraform-aurora-pgvector-runbook.md) | End-to-end Aurora provisioning runbook |
| Aurora day-2 labs, FinOps (stop/start/destroy) and IAM AssumeRole guidance | Moved to the separate `cloud-db-terraform` repo. They run against the cluster this repo's `terraform/` creates. |
| [`docker-dbre-toolbox-and-cicd.md`](docs/docker-dbre-toolbox-and-cicd.md) | Toolbox image & CI/CD pipeline |

## Licence

All rights reserved. This repository is shared for portfolio review only; see [`LICENSE`](LICENSE).
