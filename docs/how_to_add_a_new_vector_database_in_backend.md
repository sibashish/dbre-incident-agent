# Adding a New Vector Database Backend to the Troubleshooting Agent

This guide documents the **Adapter / Strategy Pattern** used in `vectordb_rag_troubleshooting.py` so you can plug any new vector database (e.g., **Qdrant**, **Weaviate**, **Milvus**, **Amazon OpenSearch**) into the Multi-Table Guardrailed RAG pipeline without duplicating RAG orchestration, Pydantic guardrails, or prompt synthesis logic.

Each step below walks through the generic architectural requirement first, followed by the exact commands and code we used to integrate **Pinecone Serverless**.

---

## Architecture Overview: Plug-and-Play Vector Adapter Pattern

```
vectordb_rag_troubleshooting.py  (--db-target docker | aurora | pinecone | <new_db>)
               │
               ▼
   Unified Dispatcher Functions (create_store, query_store_count, store_record, query_vector_db)
       ├── "docker"    ──► helper/vector_database_helper_gemini.py  (Local PostgreSQL 17 + pgvector)
       ├── "aurora"    ──► helper/vector_database_helper_gemini.py  (AWS Aurora + Secrets Manager + TLS)
       ├── "pinecone"  ──► helper/pinecone_vectordb_helper.py       (Pinecone Serverless + Namespaces)
       └── "<new_db>"  ──► helper/<new_db>_vectordb_helper.py       (Future Vector Database Backend)
```

---

## Step 1: Install the Vector Database SDK & Update Project Dependencies

### Generic Requirement
Install the official Python client library inside your active virtual environment (`.venv`) and pin it in `requirements.txt` so CI/CD builds and teammates reproduce the exact environment.

### Pinecone Implementation
1. **Install the official Pinecone v5+ SDK** *(avoid the deprecated `pinecone-client` package)*:
   ```bash
   cd /Users/sibashish/projects/ai-agentic-workflows
   source .venv/bin/activate
   pip install pinecone
   ```
2. **Record the dependency in `requirements.txt`:**
   ```bash
   grep -q "^pinecone" requirements.txt || echo "pinecone>=5.0.0" >> requirements.txt
   ```

---

## Step 2: Generate API Credentials & Configure `.env` / `.env.example`

### Generic Requirement
Provision a managed cloud cluster/index (or local container), generate an API key, store the real secret in your git-ignored `.env` file, and document placeholder variables in `.env.example`.

### Pinecone Implementation
1. **Create Account & Copy API Key:**
   * Sign in at **`https://pinecone.io`** (the Free Starter tier includes Serverless indexes on AWS `us-east-1`).
   * Navigate to **API Keys** in the left sidebar and copy your auto-generated default API key (`pcsk_...`).
2. **Add Real Credentials to `.env` (Never Committed to Git):**
   ```bash
   cat << 'EOF' >> .env

   # Pinecone Serverless Vector DB
   PINECONE_API_KEY="pcsk_your_actual_key_here"
   PINECONE_INDEX_NAME="dbre-knowledge-base"
   PINECONE_CLOUD="aws"
   PINECONE_REGION="us-east-1"
   EOF
   ```
3. **Add Sanitized Placeholders to `.env.example` (Committed to Git):**
   ```bash
   cat << 'EOF' >> .env.example

   # Pinecone Serverless Vector DB
   PINECONE_API_KEY=your_pinecone_api_key_here
   PINECONE_INDEX_NAME=dbre-knowledge-base
   PINECONE_CLOUD=aws
   PINECONE_REGION=us-east-1
   EOF
   ```

---

## Step 3: Create the Backend Helper Module (`helper/<backend>_vectordb_helper.py`)

### Generic Requirement
Create a dedicated helper module under `helper/` that handles connection pooling, index/collection lifecycle, CRUD operations, and similarity search. To plug cleanly into `vectordb_rag_troubleshooting.py`, it **must** implement four standard contract functions and return search hits using the exact shared dictionary schema:

```python
{
    "id": "<record_id>",
    "title": "<title>",
    "category": "<category>",
    "content": "<content>",
    "metadata": {...},
    "score": 0.8138,  # Rounded float similarity score
}
```

### Pinecone Implementation (`helper/pinecone_vectordb_helper.py`)
Because Pinecone does not use SQL tables or `ALTER TABLE` DDL, our helper maps relational concepts directly to Pinecone's architecture:
* **Relational Table (`dba_runbooks`, `dba_architecture_standards`) $\rightarrow$ Pinecone `namespace`** inside a single 768-dimension `cosine` Serverless index (`dbre-knowledge-base`).
* **Combined Embeddings:** Embeds `f"{title}\n{content}"` via `embed_text(..., dimensions=768)` so both Jira error codes in titles and resolution steps in bodies are captured.
* **Four Core Adapter Functions Implemented:**
  1. `create_pinecone_store(table_name, dimensions=768)` — Creates the Serverless index (`ServerlessSpec(cloud="aws", region="us-east-1")`) if missing and polls until `status["ready"]` is `True`.
  2. `query_pinecone_count(table_name)` — Calls `describe_index_stats()` to return the vector count for that namespace (`0` if empty).
  3. `store_pinecone_record(title, content, category, metadata, table_name, dimensions=768)` — Upserts `{id, values, metadata}` into the target namespace using `jira_ref` or `standard_id` as the deterministic primary key.
  4. `query_pinecone(query_text, search_type, top_k, category_filter, table_name, dimensions=768)` — Runs `index.query(..., include_metadata=True, include_values=False)` with optional metadata pre-filtering and optional Gemini LLM reranking (`hybrid_rerank`), returning the standardized match dictionary list.
* **Additional Lifecycle & CRUD Utilities Included:** `list_pinecone_indexes()`, `describe_pinecone_index()`, `configure_pinecone_index()`, `batch_upsert_pinecone_objects()`, `fetch_pinecone_objects()`, `update_pinecone_metadata()`, `delete_pinecone_objects()`, `drop_pinecone_namespace()`, and `drop_pinecone_index()`.

---

## Step 4: Validate Every Operation With a Standalone Demo Script

### Generic Requirement
Before touching the RAG agent, write a lightweight standalone demo script (`<backend>_operations_demo.py`) that exercises index creation, single & batch inserts, primary-key fetch, metadata updates, filtered similarity search, deletion, and cleanup against a temporary sandbox index.

### Pinecone Implementation (`pinecone_operations_demo.py`, kept in the v1 repo `dbre-rag-assistant`; removed from this repo on 2026-12-10)
1. **Run the 7-Step Lifecycle Demo:**
   ```bash
   python pinecone_operations_demo.py
   ```
2. **What It Verifies End-to-End:**
   * Creates temporary index `dbre-demo-sandbox` (`768` dims, `cosine`) and inspects host/status metadata.
   * Upserts a single record (`DBRE-184`) + batch records (`DBRE-192`, `DBRE-104`) into `demo_runbooks` and waits 2 seconds for Pinecone Serverless **eventual consistency** indexing.
   * Fetches `DBRE-184` directly by ID (`fetch_pinecone_objects`) and updates schemaless metadata (`owner="Core-DBRE"`, `severity=1`) without re-uploading vectors.
   * Executes filtered cosine search (`category="postgres"`), clears the namespace, disables deletion protection, and drops `dbre-demo-sandbox`.

---

## Step 5: Wire the New Backend Into `vectordb_rag_troubleshooting.py`

### Generic Requirement
Update `vectordb_rag_troubleshooting.py` in four small places so the core RAG loop, Pydantic `RelevanceCheck` gatekeeper, and Gemini prompt synthesis remain 100% backend-agnostic:

1. **Import the New Helper Functions:**
   ```python
   from helper.pinecone_vectordb_helper import (
       query_pinecone_count,
       create_pinecone_store,
       list_pinecone_indexes,
       query_pinecone,
       store_pinecone_record,
   )
   ```

2. **Route Storage & Search Calls Through `vectordb_type` Dispatchers:**
   ```python
   def create_store(table_name: str, vectordb_type: str, dimensions: int = 768) -> None:
       if vectordb_type == "pinecone":
           create_pinecone_store(table_name=table_name, dimensions=dimensions)
       else:
           create_vector_table(table_name=table_name, dimensions=dimensions, db_target=vectordb_type)

   def query_store_count(table_name: str, vectordb_type: str) -> int:
       if vectordb_type == "pinecone":
           return query_pinecone_count(table_name=table_name)
       with build_pg_connection(register_vec=False, db_target=vectordb_type) as conn:
           with conn.cursor() as cur:
               cur.execute("SELECT to_regclass(%s);", (table_name,))
               reg = cur.fetchone()
               if reg is None or reg[0] is None:
                   return 0
               cur.execute(f"SELECT COUNT(*) FROM {table_name};")
               row = cur.fetchone()
               return int(row[0]) if row else 0

   def store_record(
       title: str, content: str, category: str, metadata: dict, table_name: str, vectordb_type: str
   ) -> None:
       if vectordb_type == "pinecone":
           store_pinecone_record(title, content, category, metadata, table_name=table_name)
       else:
           store_pg_record(title, content, category, metadata, table_name=table_name, db_target=vectordb_type)

   def query_vector_db(
       query_text: str, search_type: str, top_k: int, table_name: str, vectordb_type: str
   ) -> list[dict]:
       if vectordb_type == "pinecone":
           effective_mode = "dense" if search_type in ("dense", "sparse", "hybrid") else search_type
           return query_pinecone(query_text, search_type=effective_mode, top_k=top_k, table_name=table_name)
       return query_pg_vectors(
           query_text, search_type=search_type, top_k=top_k, table_name=table_name, db_target=vectordb_type
       )
   ```

3. **Handle Backend-Specific Seeding Behavior (`seed.py`) & Pre-Flight Health Checks (`verify_target_available`):**
   * **Clearing a store:** add a branch to `delete_store_records()` in `seed.py` (Postgres drops the table, Pinecone clears the namespace) so `seed.py --reset` works on the new backend.
   * **Eventual Consistency:** if writes are eventually consistent, wait after seeding until the store reports every record, as `wait_for_pinecone_count()` does for Pinecone.
   * **Metadata types:** check what metadata the backend accepts; `tests/test_seed_data.py` already checks the seed records fit Pinecone's (scalars and lists of strings).
   * **Pre-Flight Check:** In `verify_target_available(vectordb_type)`, verify `PINECONE_API_KEY` and call `list_pinecone_indexes()` before entering the interactive prompt loop so missing credentials fail fast with a clear message.

4. **Register the New CLI Choice in `argparse` (`--db-target`):**
```python
parser.add_argument(
    "--db-target",
    choices=["docker", "aurora", "pinecone"],
    default=os.getenv("DB_TARGET", "docker"),
    help="Vector database backend: 'docker' (default), 'aurora' (AWS RDS Aurora), or 'pinecone' (Pinecone Serverless).",
)
```

## Step 6: End-to-End Verification & Git Commit

1. Test the Troubleshooting Agent on the New Backend:
```bash
python vectordb_rag_troubleshooting.py --db-target pinecone
```

	• Seed both stores first: `python seed.py --db-target pinecone`, then `python seed.py --db-target pinecone --check` should report both as current.
	• Verify specific Jira retrieval (table tabular_instance5463 doesn't exist $\rightarrow$ STD-BKP-04 + DBRE-184).
	• Verify zero false-positive Jiras on broad symptoms (unable to establish network connection $\rightarrow$ STD-CONN-01 only).
	• Verify out-of-domain guardrail rejection (What is the best recipe for chicken biryani?).
2. Commit & Push All Changes (Excluding .env)

