"""Checkpointer for the incident graph: in memory, or in PostgreSQL so an incident survives a restart."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

from config import AppConfig
from helper.vector_database_helper_gemini import build_pg_connection


def build_checkpointer(cfg: AppConfig):
    """MemorySaver, or a PostgresSaver on the store's database with its tables in the store's schema
    (checkpoints, checkpoint_blobs, checkpoint_writes), never in public (v1 keeps public.dba_*)."""
    if cfg.conversation.checkpointer == "memory":
        return MemorySaver()
    if cfg.store.target == "pinecone":
        raise SystemExit("conversation.checkpointer=postgres needs a Postgres store target (docker or aurora), not pinecone.")
    # PostgresSaver needs autocommit and dict rows; the pgvector codec is not needed (no vectors here)
    conn = build_pg_connection(register_vec=False, db_target=cfg.store.target)
    conn.autocommit = True
    conn.row_factory = dict_row
    schema = cfg.store.schema_name
    conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    conn.execute(f"SET search_path TO {schema}, public")
    saver = PostgresSaver(conn)
    saver.setup()   # creates the tables on first use, then does nothing
    return saver
