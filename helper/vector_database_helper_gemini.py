import json
import logging
import os
from pathlib import Path
from typing import Any, Literal
import boto3
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel
from helper.gemini_helper import call_gemini, embed_text
from tenancy import check_tenant_id

load_dotenv()

DEFAULT_AURORA_CA_BUNDLE = Path(__file__).resolve().parent.parent / "certs" / "global-bundle.pem"

logger = logging.getLogger("vector_db_helper")

SearchMode = Literal["dense", "sparse", "hybrid", "hybrid_rerank"]
DbTarget = Literal["docker", "aurora"]

_AURORA_PASSWORD_CACHE: dict[str, str] = {}

# Row-level security (A9): a connection opened for a tenant becomes this role, which owns nothing and cannot bypass the
# policies, and says which tenant it acts for. The connecting user (owner, admin) is exempt, so setup and reset still work.
APP_ROLE = "dbre_app"
TENANT_SETTING = "app.tenant_id"
LEGACY_TENANT = "acme"   # rows stored before tenant isolation had no tenant: they were all the first customer's


class RerankedList(BaseModel):
    ordered_ids: list[int]


def fetch_aurora_password(secret_arn: str, region: str = "us-east-1") -> str:
    """Fetch and cache the auto-generated Aurora master password from AWS Secrets Manager."""
    if secret_arn not in _AURORA_PASSWORD_CACHE:
        client = boto3.client("secretsmanager", region_name=region)
        response = client.get_secret_value(SecretId=secret_arn)
        _AURORA_PASSWORD_CACHE[secret_arn] = json.loads(response["SecretString"])["password"]
    return _AURORA_PASSWORD_CACHE[secret_arn]


def build_pg_connection(
    db_url: str | None = None,
    register_vec: bool = True,
    db_target: DbTarget | None = None,
    tenant_id: str | None = None,
) -> psycopg.Connection:
    """
    Opens a PostgreSQL connection to local Docker (default) or AWS Aurora (verify-full TLS).
    Set register_vec=False before 'CREATE EXTENSION vector' has been run on a fresh DB.
    With `tenant_id` the connection acts as that tenant: the database shows it only that tenant's rows and refuses writes
    for another (row-level security). Without it the connection is the admin's, for setup, reset and counts.
    """
    effective_target = db_target or os.getenv("DB_TARGET", "docker")

    if db_url:
        conn = psycopg.connect(db_url)
    elif effective_target == "aurora":
        secret_arn = os.environ["AURORA_SECRET_ARN"]
        region = os.getenv("AWS_REGION", "us-east-1")
        aurora_password = fetch_aurora_password(secret_arn, region=region)
        conn = psycopg.connect(
            host=os.environ["AURORA_DB_HOST"],
            port=int(os.getenv("AURORA_DB_PORT", "5432")),
            dbname=os.getenv("AURORA_DB_NAME", "consensus_db"),
            user=os.getenv("AURORA_DB_USER", "dba_admin"),
            password=aurora_password,
            sslmode="verify-full",
            sslrootcert=os.getenv("AURORA_SSL_ROOT_CERT", str(DEFAULT_AURORA_CA_BUNDLE)),
            connect_timeout=int(os.getenv("DB_CONNECT_TIMEOUT", "5")),
        )
    elif os.getenv("DATABASE_URL"):
        conn = psycopg.connect(os.environ["DATABASE_URL"])
    else:
        conn = psycopg.connect(
            host=os.getenv("DB_HOST", "localhost"),
            port=int(os.getenv("DB_PORT", "5432")),
            dbname=os.getenv("POSTGRES_DB", "consensus_db"),
            user=os.getenv("POSTGRES_USER", "dba_admin"),
            password=os.getenv("POSTGRES_PASSWORD"),
            sslmode=os.getenv("DB_SSLMODE", "prefer"),
            connect_timeout=int(os.getenv("DB_CONNECT_TIMEOUT", "5")),
        )

    if tenant_id is not None:
        become_tenant(conn, tenant_id)
    if register_vec:
        register_vector(conn)
    return conn


def become_tenant(conn: psycopg.Connection, tenant_id: str) -> None:
    """Session role dbre_app plus app.tenant_id; committed at once so a later rollback cannot undo it."""
    check_tenant_id(tenant_id)
    try:
        conn.execute(f"SET ROLE {APP_ROLE}")
    except psycopg.errors.InvalidParameterValue:
        conn.rollback()
        conn.close()
        raise RuntimeError(f"The database role {APP_ROLE} does not exist yet: run seed.py or tools.ingest once (they create it) "
                           f"before a tenant connection is opened.") from None
    conn.execute("SELECT set_config(%s, %s, false)", (TENANT_SETTING, tenant_id))
    conn.commit()


def secure_table(conn: psycopg.Connection, table_name: str) -> None:
    """Row-level security on one table: a tenant sees and writes only rows whose tenant_id is its own; with no tenant set it
    sees nothing. Adds the tenant_id column if the table predates tenancy (those rows belong to LEGACY_TENANT)."""
    schema = table_name.rpartition(".")[0] or "public"
    with conn.cursor() as cur:
        cur.execute(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS tenant_id TEXT;")
        cur.execute(f"UPDATE {table_name} SET tenant_id = %s WHERE tenant_id IS NULL;", (LEGACY_TENANT,))
        cur.execute(f"ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY;")
        cur.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {table_name};")
        cur.execute(f"CREATE POLICY tenant_isolation ON {table_name} "
                    f"USING (tenant_id = current_setting('{TENANT_SETTING}', true)) "
                    f"WITH CHECK (tenant_id = current_setting('{TENANT_SETTING}', true));")
        cur.execute(f"GRANT USAGE ON SCHEMA {schema} TO {APP_ROLE};")
        cur.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table_name} TO {APP_ROLE};")
        cur.execute(f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA {schema} TO {APP_ROLE};")


def ensure_app_role(conn: psycopg.Connection) -> None:
    """Creates the role tenants act as, and lets the connecting user switch to it."""
    with conn.cursor() as cur:
        cur.execute(f"""
            DO $$ BEGIN
                IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{APP_ROLE}') THEN
                    CREATE ROLE {APP_ROLE} NOLOGIN NOBYPASSRLS;
                END IF;
            END $$;""")
        cur.execute(f"GRANT {APP_ROLE} TO CURRENT_USER;")


def create_vector_table(
    table_name: str = "vector_objects",
    dimensions: int = 768,
    db_url: str | None = None,
    db_target: DbTarget | None = None,
) -> None:
    """Enables pgvector, creates the storage table (and its schema, for a "schema.table" name), and builds HNSW + GIN indexes."""
    schema, _, bare_name = table_name.rpartition(".")
    with build_pg_connection(db_url, register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            if schema:
                cur.execute(f"CREATE SCHEMA IF NOT EXISTS {schema};")
            conn.commit()
            register_vector(conn)

            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id SERIAL PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding VECTOR({dimensions}) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{bare_name}_hnsw
                ON {table_name} USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{bare_name}_fts_gin
                ON {table_name} USING gin (to_tsvector('simple', title || ' ' || content));
                """
            )
            ensure_app_role(conn)
            secure_table(conn, table_name)
        conn.commit()
    logger.info(f"Initialized '{table_name}' (dims={dimensions}) with HNSW + GIN indexes and tenant row-level security.")


def create_sources_table(table_name: str, db_url: str | None = None, db_target: DbTarget | None = None) -> None:
    """kb_sources: one row per ticket or document (no vectors): where it came from, its link and lifecycle."""
    schema, _, _ = table_name.rpartition(".")
    with build_pg_connection(db_url, register_vec=False, db_target=db_target) as conn:
        with conn.cursor() as cur:
            if schema:
                cur.execute(f"CREATE SCHEMA IF NOT EXISTS {schema};")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    doc_id TEXT NOT NULL,
                    source_system TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT,
                    category TEXT,
                    lifecycle TEXT,
                    owner TEXT,
                    updated_at DATE,
                    content_hash TEXT NOT NULL,
                    seed_fingerprint TEXT,
                    tenant_id TEXT
                );
                """
            )
            cur.execute(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS tenant_id TEXT;")      # a kb_sources made before A9
            cur.execute(f"UPDATE {table_name} SET tenant_id = split_part(doc_id, ':', 1) WHERE tenant_id IS NULL AND doc_id LIKE '%:%:%';")
            ensure_app_role(conn)
            secure_table(conn, table_name)
            # one row per tenant and document: two tenants may hold the same doc_id (seed data does). Tables made before A9 had doc_id alone.
            cur.execute(f"ALTER TABLE {table_name} ALTER COLUMN tenant_id SET NOT NULL;")
            cur.execute("SELECT conname FROM pg_constraint WHERE conrelid = %s::regclass AND contype = 'p';", (table_name,))
            primary = cur.fetchone()
            cur.execute("SELECT count(*) FROM pg_constraint c, unnest(c.conkey) k WHERE c.conrelid = %s::regclass AND c.contype = 'p';", (table_name,))
            if primary is None or cur.fetchone()[0] == 1:
                if primary is not None:
                    cur.execute(f"ALTER TABLE {table_name} DROP CONSTRAINT {primary[0]};")
                cur.execute(f"ALTER TABLE {table_name} ADD PRIMARY KEY (tenant_id, doc_id);")
        conn.commit()


def store_source_rows(rows: list[dict], table_name: str, tenant_id: str, db_url: str | None = None,
                      db_target: DbTarget | None = None) -> None:
    """Upserts one tenant's kb_sources rows by doc_id. The database refuses a row that belongs to another tenant."""
    columns = ["doc_id", "source_system", "content_type", "title", "url", "category",
               "lifecycle", "owner", "updated_at", "content_hash", "seed_fingerprint", "tenant_id"]
    placeholders = ", ".join(["%s"] * len(columns))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns if c not in ("doc_id", "tenant_id"))
    with build_pg_connection(db_url, register_vec=False, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            for row in rows:
                cur.execute(
                    f"INSERT INTO {table_name} ({', '.join(columns)}) VALUES ({placeholders}) "
                    f"ON CONFLICT (tenant_id, doc_id) DO UPDATE SET {updates};",
                    [{**row, "tenant_id": tenant_id}.get(c) for c in columns],
                )
        conn.commit()


def query_source_rows(doc_ids: list[str], table_name: str, tenant_id: str, db_url: str | None = None,
                      db_target: DbTarget | None = None) -> list[dict]:
    """One tenant's kb_sources rows for the given doc_ids (link, lifecycle, owner, updated_at)."""
    if not doc_ids:
        return []
    with build_pg_connection(db_url, register_vec=False, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT doc_id, source_system, content_type, title, url, lifecycle, owner, updated_at "
                f"FROM {table_name} WHERE doc_id = ANY(%s) AND tenant_id = %s ORDER BY doc_id;",
                (doc_ids, tenant_id),
            )
            names = [column.name for column in cur.description]
            return [dict(zip(names, row)) for row in cur.fetchall()]


def store_pg_record(
    title: str,
    content: str,
    category: str = "general",
    metadata: dict[str, Any] | None = None,
    table_name: str = "vector_objects",
    dimensions: int = 768,
    db_url: str | None = None,
    db_target: DbTarget | None = None,
    *,
    tenant_id: str,
) -> int:
    """Vectorizes content and stores the record + metadata for one tenant in PostgreSQL, returning its new ID."""
    vector = embed_text(f"{title}\n{content}", dimensions=dimensions)
    meta_payload = Jsonb(metadata or {})

    with build_pg_connection(db_url, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {table_name} (title, category, content, metadata, embedding, tenant_id)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (title, category, content, meta_payload, vector, tenant_id),
            )
            row = cur.fetchone()
            if row is None:
                raise RuntimeError("Failed to retrieve inserted record ID.")
            new_id = int(row[0])
        conn.commit()

    logger.info(f"Stored vector object id={new_id} title='{title}' in '{table_name}'.")
    return new_id


def query_pg_record(
    object_id: int,
    table_name: str = "vector_objects",
    db_url: str | None = None,
    db_target: DbTarget | None = None,
    *,
    tenant_id: str,
) -> dict[str, Any] | None:
    """Retrieves a single stored vector object and its metadata by primary key ID, if it is this tenant's."""
    with build_pg_connection(db_url, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"""
                SELECT id, title, category, content, metadata, embedding, created_at
                FROM {table_name}
                WHERE id = %s AND tenant_id = %s;
                """,
                (object_id, tenant_id),
            )
            return cur.fetchone()


def query_pg_vectors(
    query_text: str,
    search_type: SearchMode = "hybrid",
    top_k: int = 3,
    alpha: float = 0.5,
    language: str = "simple",
    category_filter: str | None = None,
    table_name: str = "vector_objects",
    dimensions: int = 768,
    db_url: str | None = None,
    db_target: DbTarget | None = None,
    *,
    tenant_id: str,
) -> list[dict[str, Any]]:
    """
    One tenant's records only: the query filters on tenant_id and the database enforces it again (row-level security).
    Unified retrieval interface supporting 4 production search modes:
      - 'dense': Pure pgvector semantic cosine similarity (<=>)
      - 'sparse': Pure PostgreSQL full-text keyword search (ts_rank_cd + GIN)
      - 'hybrid': Weighted blend of sparse keyword + dense vector scores via alpha
      - 'hybrid_rerank': Two-stage retrieval (Hybrid candidate fetch -> Gemini LLM reranking)
    """
    if search_type not in ("dense", "sparse", "hybrid", "hybrid_rerank"):
        raise ValueError(f"Unsupported search_type: {search_type}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0")

    # records marked obsolete at the source stay stored for audit but are never retrieved; rows without the key are active
    # (v1 rows, seed rows), so no column is needed on tables that predate ingestion
    where_sql = "WHERE tenant_id = %s AND (metadata->>'lifecycle') IS DISTINCT FROM 'obsolete'" + (" AND category = %s" if category_filter else "")
    filter_params: list[Any] = [tenant_id] + ([category_filter] if category_filter else [])
    fetch_limit = top_k * 3 if search_type == "hybrid_rerank" else top_k

    with build_pg_connection(db_url, db_target=db_target, tenant_id=tenant_id) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            if search_type == "dense":
                query_vector = embed_text(query_text, dimensions=dimensions)
                sql = f"""
                    SELECT
                        id, title, category, content, metadata,
                        ROUND((1 - (embedding <=> %s::vector))::numeric, 4) AS score
                    FROM {table_name}
                    {where_sql}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                """
                params = [query_vector, *filter_params, query_vector, fetch_limit]
                cur.execute(sql, params)
                results = cur.fetchall()

            elif search_type == "sparse":
                sql = f"""
                    SELECT
                        id, title, category, content, metadata,
                        ROUND(
                            ts_rank_cd(
                                to_tsvector(%s, title || ' ' || content),
                                plainto_tsquery(%s, %s)
                            )::numeric, 4
                        ) AS score
                    FROM {table_name}
                    {where_sql}
                    ORDER BY score DESC
                    LIMIT %s;
                """
                params = [language, language, query_text, *filter_params, fetch_limit]
                cur.execute(sql, params)
                results = cur.fetchall()

            else:
                query_vector = embed_text(query_text, dimensions=dimensions)
                sql = f"""
                    WITH scored AS (
                        SELECT
                            id, title, category, content, metadata,
                            ts_rank_cd(
                                to_tsvector(%s, title || ' ' || content),
                                plainto_tsquery(%s, %s)
                            ) AS sparse_score,
                            (1 - (embedding <=> %s::vector)) AS dense_score
                        FROM {table_name}
                        {where_sql}
                    )
                    SELECT
                        id, title, category, content, metadata,
                        ROUND(sparse_score::numeric, 4) AS sparse_score,
ROUND(dense_score::numeric, 4) AS dense_score,
                        ROUND(((sparse_score * %s) + (dense_score * %s))::numeric, 4) AS score
                    FROM scored
                    ORDER BY score DESC
                    LIMIT %s;
                """
                params = [
                    language,
                    language,
                    query_text,
                    query_vector,
                    *filter_params,
                    1.0 - alpha,
                    alpha,
                    fetch_limit,
                ]
                cur.execute(sql, params)
                results = cur.fetchall()

    if search_type == "hybrid_rerank" and len(results) > 1:
        candidates_text = "\n".join(
            f"ID={r['id']} | Title: {r['title']} | Desc: {r['content']} | Meta: {r['metadata']}"
            for r in results
        )
        rerank_prompt = (
            f"User Request: '{query_text}'\n\n"
            f"Rank these candidate items from best match to worst match based strictly on how well "
            f"they satisfy the technical symptoms and constraints:\n{candidates_text}"
        )
        reranked: RerankedList = call_gemini(
            prompt=rerank_prompt,
            system_instruction="You are a precise search relevance reranker. Return IDs ordered best-first.",
            temperature=0.0,
            response_schema=RerankedList,
        )
        id_map = {r["id"]: r for r in results}
        ordered = [id_map[i] for i in reranked.ordered_ids if i in id_map]
        remaining = [r for r in results if r["id"] not in set(reranked.ordered_ids)]
        results = (ordered + remaining)[:top_k]

    logger.info(f"search_type={search_type} | returned={len(results)} | query='{query_text[:35]}...'")
    return results
