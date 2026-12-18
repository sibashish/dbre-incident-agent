# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Python toolkit for LLM-powered agentic workflows and a multi-table "guardrailed" RAG troubleshooting assistant for DBRE incidents. The gate and answer synthesis run on Gemini or Claude; embeddings always use Gemini. The same RAG pipeline can run against three vector backends: local Docker PostgreSQL 17 + pgvector, AWS Aurora PostgreSQL, or Pinecone Serverless. The repo also has infra for these: Terraform (Aurora), the DBRE toolbox Dockerfile (CI builds it in `dbre-rag-assistant`), and a k8s ops pod. The retrieval latency benchmark moved to the separate `ai-benchmarks` repo.

This is the `dbre-incident-agent` repo, started on 2026-12-08 from the full history of `dbre-rag-assistant` (tag `v1.0-assistant`; that repo now takes fixes only). New agent work goes here: the LangGraph incident flow, the read-only MCP server (no write, approve or apply tools over MCP), LangSmith tracing and evaluators, and the Terraform guardian. The DBRE toolbox image and its GitHub Actions workflow stay in `dbre-rag-assistant`; the `docker/dbre-toolbox` sources here are inherited, not built by CI. `latest-docker.json` (Gemini) was re-run on seed fingerprint `b55aab62c421` on 2026-12-15 (after refactor step 3); the other Gemini files and the Aurora files in `evals/results/` predate it and are stale until re-run.

## Keeping this file current

When a change affects commands, environment variables, architecture or conventions described here, update this file in the same commit. Before committing, check that nothing here has become wrong.

## Commands

There is no linter config or build step. `pytest` runs two kinds of tests: fast unit tests in `tests/` (about 1 second, no API, embedding or database calls; the LLM and search are faked) and the LLM gate evals in `evals/` (skipped unless `RUN_EVALS=1`; they call the selected LLM, about 1 minute on Claude and 2–7 minutes on Gemini, plus Gemini embeddings unless the embedding cache is warm):

```bash
pytest                                             # unit tests only (evals are skipped)
RUN_EVALS=1 pytest -s                              # RelevanceCheck gate vs evals/triage_golden.json on docker
RUN_EVALS=1 EVAL_DB_TARGET=pinecone pytest -s      # same against another backend
RUN_EVALS=1 pytest -s -k forbidden                 # one metric (the fixture still runs every case)
RUN_EVALS=1 LLM_PROVIDER=claude pytest -s          # Claude as the gate LLM (needs ANTHROPIC_API_KEY)
GATE_IMPL=langchain RUN_EVALS=1 LLM_PROVIDER=claude pytest -s   # same gate via LangChain structured output (comparison; writes latest-<target>-claude-langchain.json)
```

Gemini runs are pinned to one model (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`, the model behind the committed Gemini baselines), so a rate limit is retried on that model (or fails the run) instead of silently switching models; the model is recorded as `llm_model` in the results. They assert aggregate thresholds (not per-case results) and write `evals/results/latest-<target>.json` (`latest-<target>-claude.json` when `LLM_PROVIDER=claude`; a `-norerank` suffix when `RERANKER=off` or the reranker isn't installed, compared against the default reranked baseline). The committed version of that file is the baseline; `evals/compare_baseline.py` prints the run against it at the end (or standalone: `python evals/compare_baseline.py <file> [--against <rev>]`). The scripts are interactive CLIs (they prompt with `input()`) and are run from the repo root, so `helper.*` imports resolve.

```bash
source .venv/bin/activate && pip install -r requirements.txt -r requirements-reranker.txt   # reranker deps are optional but on by default
cp .env.example .env                                           # GEMINI_API_KEY, ANTHROPIC_API_KEY, POSTGRES_*, PINECONE_*

docker compose up -d postgres-pgvector        # local pgvector (container: consensus_pgvector)
docker compose --profile tools run --rm dbre-toolbox   # optional DBRE toolbox container

python vectordb_rag_troubleshooting.py --db-target docker|aurora|pinecone   # default: store.target in config/default.yaml
python vectordb_rag_troubleshooting.py --reranker off   # skip the cross-encoder (on by default)
python vectordb_rag_troubleshooting.py --set retrieval.tickets.top_k=5   # override any setting in the YAML

tail -f gemini_telemetry.log       # all LLM/embedding telemetry goes here, not stdout
```

Seed each backend before demos and evals (non-interactive; the assistant and the evals no longer seed):

```bash
python seed.py --db-target docker             # seeds empty stores, reports stale ones (exit 1)
python seed.py --db-target aurora --reset     # drop the stores and seed again; needed after editing seed_data.py
python seed.py --db-target pinecone --check   # report only: empty / stale / current
```

Aurora target: set `AURORA_DB_HOST` and `AURORA_SECRET_ARN` (the password is fetched from Secrets Manager via boto3, so AWS credentials must be valid). It connects with `sslmode=verify-full` using `certs/global-bundle.pem` (resolved from the repo root, override with `AURORA_SSL_ROOT_CERT`). Terraform lives in `terraform/environments/dev` (S3 remote state; assumes `TerraformDeployRole`). See `docs/terraform-aurora-pgvector-runbook.md`. The Aurora day-2 labs, FinOps (stop/start/destroy) and IAM AssumeRole docs live in the separate `cloud-db-terraform` repo, not here.

## Conventions

**Settings live in `config/default.yaml`**, loaded by `config.py` (`load_config()`, Pydantic models, unknown keys rejected) as the first step of `main()` and passed down as `cfg` (or one section, e.g. `cfg.store`). Layers, last wins: the YAML, then environment variables listed in `ENV_OVERRIDES` (`DB_TARGET`, `DB_SCHEMA`, `LLM_PROVIDER`, `ENGINE_FILTER`, `RERANKER`, `RERANKER_MODEL`, `RERANKER_REVISION`, `RERANK_FETCH_K`, `GATE_IMPL`, `GATE_LC_MODEL`, `WEB_SEARCH`, `WEB_SEARCH_DOMAINS`), then command-line flags and `--set section.key=value`. Secrets and connection details stay in `.env`. Settings marked `[storage]` in the YAML need `seed.py --reset` after a change. Modules never read settings at import; tests use `load_config(environ={})` for the shipped defaults.

**Stores never shared with v1.** Postgres tables live in their own schema (`store.schema` in the YAML, default `knowledge`): `knowledge.kb_tickets`, `knowledge.kb_documents` (vectors) and `knowledge.kb_sources` (one row per ticket or document: link, lifecycle, owner, content hash; Postgres targets only). kb = knowledge base. v1 (`dbre-rag-assistant`) keeps `public.dba_*` in the same database; never write to those from here. Pinecone uses the bare table names as namespaces.

Function names use verb prefixes: `run_` (composes steps), `call_` (one raw LLM request), `query_` (search a store), `create_` / `store_` / `delete_` (schema and records), `fetch_` (external API), `build_` (client, prompt, object), `detect_` / `select_` / `filter_` (decide, no I/O), `compose_` (assemble output), `generate_` (LLM writes text), `check_` (evaluator), `verify_` (precondition that exits), `is_` (bool), `to_` (conversion). `ask_` is reserved for reading user input. Never `handle`, `process`, `do`, `helper`, `utils`.

## Architecture

**LLM provider dispatch.** `helper/llm.py` `call_llm` routes to Gemini or Claude by `provider` (else `$LLM_PROVIDER`, default `gemini`); the RAG script exposes it as `--llm-provider`. `helper/claude_helper.py` mirrors `call_gemini`'s contract (fallback `DEFAULT_CLAUDE_MODELS` Haiku 5.5 → Sonnet 5.5, Pydantic output via `messages.parse`) but ignores `temperature` (current Claude models reject sampling params; `CLAUDE_EFFORT` is the lever) and treats refusals/truncation as fallback triggers. Both helpers and `call_llm` take an optional `history` (earlier turns as `[{"role": "user" | "assistant", "content": str}]`, sent before `prompt`) for multi-turn calls. Claude has no embedding model, so embeddings always go through Gemini. Other scripts still call `call_gemini` directly.

**`helper/gemini_helper.py`** owns embeddings, the telemetry log setup, and the Gemini LLM calls:
- `call_gemini(prompt, response_schema=PydanticModel)` walks `DEFAULT_FALLBACK_MODELS` in order on any exception, with a 15s client timeout. A `model` argument or the `GEMINI_MODEL` env var pins one model with no fallback; a pinned model retries itself on 429/5xx and timeouts (`is_transient_error()`, `PINNED_MODEL_RETRY_DELAYS`, ~37s of waits) instead. When a schema is passed it returns a validated Pydantic instance; otherwise it returns a string.
- `embed_text()` uses a single embedding model (`gemini-embedding-001`) and retries it on 429/5xx and timeouts (`EMBEDDING_RETRY_DELAYS`). Never add a fallback embedding model: vectors from different models aren't comparable with stored ones. Results are cached in `.cache/embeddings.sqlite3` (repo root by default) (SQLite, keyed by model/dims/task_type/text; `EMBEDDING_CACHE=off` disables it), so repeat evals don't spend the 1,000/day free-tier embedding quota. All stores assume **768 dimensions**.
- LangSmith tracing (E-017 step 1): `@traceable` (from `langsmith`) on the retrieval and gate steps (`run_retrieval_and_gate`, `query_candidates` as `retriever`, `compose_internal_references`, `check_relevance` and both gate implementations), `call_gemini` / `call_claude` (`llm`), `embed_text` (`embedding`) and `rerank_with_cross_encoder`. Off unless `LANGSMITH_TRACING=true`, so tests and evals send nothing. Destination: `LANGSMITH_AGENT_ID` + `LANGSMITH_AGENT_ENVIRONMENT` (the agent's environment) or `LANGSMITH_PROJECT`, never both (with both the SDK traces nothing). `load_dotenv()` doesn't override shell variables, so a `LANGSMITH_*` exported in the shell wins over `.env`.
- Logging goes to `GEMINI_LOG_FILE` (default `gemini_telemetry.log` in the repo root, whatever the current folder), so stdout stays clean for the interactive CLIs.

**Vector backend adapter pattern.** `vectordb_rag_troubleshooting.py` defines four dispatcher functions: `create_store`, `query_store_count`, `store_record`, `query_vector_db`. Each one branches on `vectordb_type`:
- `docker` / `aurora` → `helper/vector_database_helper_gemini.py`. `build_pg_connection(db_target=...)` picks the connection: an explicit `db_url`, else Aurora (Secrets Manager + verify-full TLS) when the target is `aurora`, else the `DATABASE_URL` env var, else the local `POSTGRES_*` env vars. Each "table" has HNSW cosine and GIN `to_tsvector('simple', ...)` indexes plus a JSONB `metadata` column.
- `pinecone` → `helper/pinecone_vectordb_helper.py`. One index (`PINECONE_INDEX_NAME`), with each SQL table name mapped to a Pinecone **namespace**. Record IDs are deterministic: `jira_ref` or `standard_id` from the metadata. Pinecone only supports `dense` and `hybrid_rerank`, so the dispatcher downgrades `sparse`/`hybrid` to `dense`. Writes are eventually consistent (`seed.py` waits until the namespace reports every record).
- Every backend's search must return the same hit shape: `{id, title, category, content, metadata, score}`. When adding a new backend, follow `docs/how_to_add_a_new_vector_database_in_backend.md`: a new `helper/<db>_vectordb_helper.py` implementing the four contract functions, a branch in each dispatcher, a new `--db-target` choice, and a case in `verify_target_available()`.

**Search modes** (`SearchMode`): `dense`, `sparse`, `hybrid` (blended by `alpha`), and `hybrid_rerank` (hybrid candidates reranked by Gemini through the `RerankedList` schema).

**RAG flow** (`run_query`):
1. Hybrid search on `kb_tickets` (past Jira fixes, `jira_ref` metadata) and a dense top-3 search on `kb_documents` (playbooks with `standard_id` and `confluence_url` metadata). `run_retrieval_and_gate()` does steps 1–2 without printing, as one call per step: `detect_engine_family()` → `query_candidates()` (search, then the engine filter) → `rerank_with_cross_encoder()` → `check_relevance()` (builds the gate prompt, runs the hand-built or LangChain gate); the evals call it directly. The cross-encoder reranker is **on by default** (`RERANKER=bge`; `RERANKER=off` or `--reranker off` disables it; without `sentence-transformers` installed it is skipped with a notice, `is_reranker_enabled()` = requested and installed). Runbooks are over-fetched (`reranker.fetch_k`, 9) and a local cross-encoder (`BAAI/bge-reranker-v2-m3`, pinned revision, lazily imported) reorders them to the top 3 (`helper/reranker_helper.py`). It is the standard retrieve-then-rerank pattern, and on the 22-ticket data it is what ranks the right ticket first in every golden case (the gate already rejected the near-duplicate without it); playbooks are not reranked because both tested models ranked them worse than vector search (`docs/rerankers-explained.md`). When the symptom names exactly one database engine family (`detect_engine_family()`: mysql, postgres, mongodb, redis, cassandra, oracle, sqlserver), runbooks are over-fetched and tickets whose `engine` metadata is for another engine are dropped before reranking and the gate (`filter_by_engine()`; multi-engine tickets stay). `ENGINE_FILTER=off` (or `retrieval.engine_filter.enabled: false`) disables it. Playbooks with an `engines` metadata list (all but the network, backup and security playbooks list mysql and postgres) are filtered the same way (top 9 fetched, top 3 kept; `detect_record_engines()`); playbooks without one apply to any engine. Stores only see a changed `engines` list after `seed.py --reset`.
2. A `RelevanceCheck` Pydantic gate decides three things: `is_valid_db_issue` (rejects off-topic queries), `relevant_standard_id` (at most one of the 3 candidate playbooks), and `relevant_jira_ids` (drops false-positive tickets).
3. The answer has two separate sections and the model never blends them. Section 1 (internal references) prints the gate-approved playbook and tickets verbatim (`compose_internal_references()`: ID, title, link, metadata, excerpt), with no LLM rewriting, plus `detect_stale_records()` for open tickets and records whose `last_updated` is older than `display.stale_after_days` (730). Section 2 (AI guidance) is a separate LLM call that receives the symptom only (`build_guidance_prompt()`), so a stale runbook can't leak into it, and it is labelled as unverified general knowledge.
4. Section 3 is a follow-up conversation for the same incident (`IncidentSession`, driven by `run_session()`; `route_input()` never calls `input()`, so `tests/` drives it with a fake LLM). The LLM keeps the history (`conversation.max_history_messages`, always keeping the first exchange). Internal records are not injected into follow-ups; they reach the LLM only through `/compare <ID>`. Other commands: `/sources` (reprint Section 1), `/search <text>` (new retrieval and gate, replaces the references), `/summary`, `/new`, `exit`.
5. Optional web search for Section 2 (`--web-search` or `WEB_SEARCH=on`, Claude provider only, off by default): `call_claude_web_search()` in `helper/claude_helper.py` uses the basic `web_search_20250305` server tool (direct calls, no dynamic filtering) restricted to `DEFAULT_WEB_SEARCH_DOMAINS` (override with `WEB_SEARCH_DOMAINS`), `max_uses` 3, and continues `pause_turn`. The symptom is passed through `redact_secrets()` first (hostnames, IPs, emails, account IDs, ARNs, access keys, password values), the system prompt marks web content as untrusted, and cited URLs are listed under the answer. Only the first Section 2 answer searches; follow-ups use the normal conversation. Gemini is not supported because its search grounding has no domain allowlist.

**Seed data.** `seed_data.py` holds the sample records: 22 Jira-style tickets (`TICKETS`: key, summary, description, root cause, resolution, comments, status, resolution status, engine, severity, dates, components) and 8 Confluence-style playbooks (`PLAYBOOKS`: overview, how to diagnose, pre-implementation, implementation, post-implementation, escalation, owner, `engines`). Only `content` is embedded and shown to the gate: `KEY: summary` + description + root cause + resolution for tickets, `ID: title` + overview + how to diagnose + implementation for playbooks; comments and pre/post-implementation steps stay in metadata and are printed in Section 1 only. Pinecone metadata takes only scalars and lists of strings, so comments are strings. Links use the reserved `.example` domain. `seed.py` stores `SEED_FINGERPRINT` (a hash of all records) on every record; `seed_status()` reports each store as `empty`, `stale` (wrong count or other fingerprint) or `current`. The CLI's `verify_stores_ready()` exits on an empty store and warns on a stale one; the evals refuse to run unless both stores are current and record the fingerprint in the results file (`compare_baseline.py` notes a seed change). When writing seed text, don't reuse wording from held-out eval queries. `detect_ticket_engines()` parses `engine` metadata with `ENGINE_PATTERNS`, so tickets for any engine family are filtered correctly.
