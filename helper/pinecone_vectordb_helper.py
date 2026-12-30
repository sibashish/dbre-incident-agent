import hashlib
import json
import logging
import os
import time
from typing import Any

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from helper.gemini_helper import call_gemini, embed_text
from secret_resolver import env_secret
from helper.vector_database_helper_gemini import RerankedList, SearchMode

load_dotenv()

logger = logging.getLogger("pinecone_vectordb_helper")

_PC_CLIENT: Pinecone | None = None


def build_pinecone_client() -> Pinecone:
    """Returns a cached Pinecone SDK client initialized from PINECONE_API_KEY."""
    global _PC_CLIENT
    if _PC_CLIENT is None:
        api_key = env_secret("PINECONE_API_KEY")
        if not api_key:
            raise KeyError("PINECONE_API_KEY")
        _PC_CLIENT = Pinecone(api_key=api_key)
    return _PC_CLIENT


def get_default_index_name() -> str:
    return os.getenv("PINECONE_INDEX_NAME", "dbre-knowledge-base")


# ==============================================================================
# 1. INDEX LIFECYCLE OPERATIONS (Create, List, Describe, Configure, Drop)
# ==============================================================================


def create_pinecone_index(
    index_name: str | None = None,
    dimension: int = 768,
    metric: str = "cosine",
    cloud: str | None = None,
    region: str | None = None,
) -> str:
    """Creates a Pinecone Serverless index if it does not exist and waits until ready."""
    pc = build_pinecone_client()
    target_index = index_name or get_default_index_name()

    if not pc.has_index(target_index):
        target_cloud = cloud or os.getenv("PINECONE_CLOUD", "aws")
        target_region = region or os.getenv("PINECONE_REGION", "us-east-1")
        logger.info(f"Creating Pinecone index '{target_index}' (dims={dimension}, metric={metric})...")
        pc.create_index(
            name=target_index,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(cloud=target_cloud, region=target_region),
        )
        while not pc.describe_index(target_index).status["ready"]:
            time.sleep(1)

    logger.info(f"Pinecone index '{target_index}' is ready.")
    return target_index


def create_pinecone_store(
    table_name: str = "vector_objects",
    dimensions: int = 768,
    index_name: str | None = None,
) -> None:
    """Adapter-compatible initializer (maps table_name to a Pinecone namespace)."""
    target_index = create_pinecone_index(index_name=index_name, dimension=dimensions)
    logger.info(f"Initialized Pinecone index '{target_index}' for namespace '{table_name}'.")


def list_pinecone_indexes() -> list[str]:
    """Lists all Pinecone index names in the current project."""
    pc = build_pinecone_client()
    return [idx["name"] for idx in pc.list_indexes()]


def describe_pinecone_index(index_name: str | None = None) -> dict[str, Any]:
    """Returns configuration metadata, host endpoint, and readiness status for an index."""
    pc = build_pinecone_client()
    target_index = index_name or get_default_index_name()
    desc = pc.describe_index(target_index)
    return {
        "name": desc.name,
        "dimension": desc.dimension,
        "metric": desc.metric,
        "host": desc.host,
        "status": dict(desc.status),
    }


def get_pinecone_index_stats(index_name: str | None = None) -> dict[str, Any]:
    """Returns total vector counts and per-namespace vector counts."""
    pc = build_pinecone_client()
    target_index = index_name or get_default_index_name()
    if not pc.has_index(target_index):
        return {"total_vector_count": 0, "namespaces": {}}
    stats = pc.Index(target_index).describe_index_stats()
    return {
        "dimension": stats.get("dimension"),
        "total_vector_count": int(stats.get("total_vector_count", 0)),
        "namespaces": {
            ns: int(info.get("vector_count", 0))
            for ns, info in (stats.get("namespaces") or {}).items()
        },
    }


def query_pinecone_count(table_name: str, index_name: str | None = None) -> int:
    """Returns the number of vectors stored inside a specific namespace."""
    stats = get_pinecone_index_stats(index_name=index_name)
    return int(stats["namespaces"].get(table_name, 0))


def configure_pinecone_index(
    index_name: str | None = None,
    deletion_protection: str = "disabled",
) -> None:
    """Modifies mutable index settings such as deletion_protection ('enabled' | 'disabled')."""
    pc = build_pinecone_client()
    target_index = index_name or get_default_index_name()
    pc.configure_index(name=target_index, deletion_protection=deletion_protection)
    logger.info(f"Updated index '{target_index}' deletion_protection='{deletion_protection}'.")


def drop_pinecone_index(index_name: str | None = None) -> bool:
    """Drops an entire Pinecone index permanently. Returns True if deleted."""
    pc = build_pinecone_client()
    target_index = index_name or get_default_index_name()
    if pc.has_index(target_index):
        pc.delete_index(target_index)
        logger.info(f"Dropped Pinecone index '{target_index}'.")
        return True
    return False


# ==============================================================================
# 2. RECORD CRUD & METADATA OPERATIONS (Upsert, Batch, Fetch, Update, Delete)
# ==============================================================================


def _build_record_payload(
    title: str,
    content: str,
    category: str = "general",
    metadata: dict[str, Any] | None = None,
    record_id: str | None = None,
    dimensions: int = 768,
) -> dict[str, Any]:
    vector = embed_text(f"{title}\n{content}", dimensions=dimensions)
    meta = dict(metadata or {})
    resolved_id = (
        record_id
        or str(meta.get("jira_ref") or meta.get("standard_id") or "")
        or hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
    )

    pinecone_meta: dict[str, Any] = {
        "title": title,
        "category": category,
        "content": content,
        "metadata_json": json.dumps(meta),
    }
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            pinecone_meta[k] = v

    return {"id": resolved_id, "values": vector, "metadata": pinecone_meta}


def store_pinecone_record(
    title: str,
    content: str,
    category: str = "general",
    metadata: dict[str, Any] | None = None,
    table_name: str = "vector_objects",
    dimensions: int = 768,
    record_id: str | None = None,
    index_name: str | None = None,
) -> str:
    """Embeds title + content and upserts a single record into a Pinecone namespace."""
    pc = build_pinecone_client()
    index = pc.Index(index_name or get_default_index_name())
    payload = _build_record_payload(
        title=title,
        content=content,
        category=category,
        metadata=metadata,
        record_id=record_id,
        dimensions=dimensions,
    )
    index.upsert(vectors=[payload], namespace=table_name)
    logger.info(f"Upserted Pinecone id={payload['id']} into namespace='{table_name}'.")
    return str(payload["id"])


def batch_upsert_pinecone_objects(
    records: list[dict[str, Any]],
    table_name: str = "vector_objects",
    dimensions: int = 768,
    batch_size: int = 100,
    index_name: str | None = None,
) -> list[str]:
    """
    Bulk-embeds and upserts multiple records in batches (best practice for production loads).
    Each item in `records` expects: {'title': ..., 'content': ..., 'category': ..., 'metadata': ...}.
    """
    pc = build_pinecone_client()
    index = pc.Index(index_name or get_default_index_name())
    upserted_ids: list[str] = []

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        vectors = [
            _build_record_payload(
                title=item["title"],
                content=item["content"],
                category=item.get("category", "general"),
                metadata=item.get("metadata"),
                record_id=item.get("id"),
                dimensions=dimensions,
            )
            for item in chunk
        ]
        index.upsert(vectors=vectors, namespace=table_name)
        upserted_ids.extend(str(v["id"]) for v in vectors)

    logger.info(f"Batch upserted {len(upserted_ids)} vectors into namespace='{table_name}'.")
    return upserted_ids


def fetch_pinecone_objects(
    ids: list[str],
    table_name: str = "vector_objects",
    include_values: bool = False,
    index_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetches one or more records directly by primary key ID(s) (equivalent to SELECT ... WHERE id IN ...)."""
    pc = build_pinecone_client()
    index = pc.Index(index_name or get_default_index_name())
    response = index.fetch(ids=ids, namespace=table_name)

    fetched: dict[str, dict[str, Any]] = {}
    for rec_id, vec_obj in (response.vectors or {}).items():
        raw_meta = dict(vec_obj.metadata or {})
        nested_meta = json.loads(raw_meta.pop("metadata_json", "{}"))
        item: dict[str, Any] = {
            "id": rec_id,
            "title": raw_meta.get("title", ""),
            "category": raw_meta.get("category", "general"),
            "content": raw_meta.get("content", ""),
            "metadata": nested_meta,
            "flat_metadata": raw_meta,
        }
        if include_values:
            item["values"] = list(vec_obj.values or [])
        fetched[rec_id] = item
    return fetched


def update_pinecone_metadata(
    record_id: str,
    set_metadata: dict[str, Any],
    table_name: str = "vector_objects",
    index_name: str | None = None,
) -> None:
    """
    Adds new metadata fields or updates existing fields on a record without re-uploading its vector
    (replaces SQL ALTER TABLE ADD COLUMN + UPDATE).
    """
    pc = build_pinecone_client()
    index = pc.Index(index_name or get_default_index_name())
    index.update(id=record_id, set_metadata=set_metadata, namespace=table_name)
    logger.info(f"Updated metadata for id={record_id} in namespace='{table_name}'.")


def delete_pinecone_objects(
    ids: list[str],
    table_name: str = "vector_objects",
    index_name: str | None = None,
) -> None:
    """Deletes specific vector records by ID from a namespace."""
    pc = build_pinecone_client()
    index = pc.Index(index_name or get_default_index_name())
    index.delete(ids=ids, namespace=table_name)
    logger.info(f"Deleted ids={ids} from namespace='{table_name}'.")


def drop_pinecone_namespace(
    table_name: str,
    index_name: str | None = None,
) -> None:
    """Deletes all vectors inside a namespace (equivalent to TRUNCATE / DROP TABLE for one collection)."""
    pc = build_pinecone_client()
    index = pc.Index(index_name or get_default_index_name())
    stats = get_pinecone_index_stats(index_name=index_name)
    if table_name in stats["namespaces"]:
        index.delete(delete_all=True, namespace=table_name)
        logger.info(f"Cleared all vectors in namespace='{table_name}'.")


# ==============================================================================
# 3. SIMILARITY SEARCH & LLM RERANKING
# ==============================================================================


def query_pinecone(
    query_text: str,
    search_type: SearchMode = "dense",
    top_k: int = 3,
    category_filter: str | None = None,
    metadata_filter: dict[str, Any] | None = None,
    table_name: str = "vector_objects",
    dimensions: int = 768,
    index_name: str | None = None,
) -> list[dict[str, Any]]:
    """
    Runs cosine similarity search on Pinecone Serverless with optional metadata pre-filtering
    and optional Gemini LLM reranking ('hybrid_rerank').
    """
    pc = build_pinecone_client()
    index = pc.Index(index_name or get_default_index_name())
    fetch_limit = top_k * 3 if search_type == "hybrid_rerank" else top_k
    query_vector = embed_text(query_text, dimensions=dimensions)
    combined_filter: dict[str, Any] = dict(metadata_filter or {})
    if category_filter:
        combined_filter["category"] = {"$eq": category_filter}
    response = index.query(
        vector=query_vector,
        top_k=fetch_limit,
        namespace=table_name,
        filter=combined_filter if combined_filter else None,
        include_metadata=True,
        include_values=False,
    )
    results: list[dict[str, Any]] = []
    for match in response.get("matches", []):
        raw_meta = dict(match.get("metadata") or {})
        nested_meta = json.loads(raw_meta.pop("metadata_json", "{}"))
        for k, v in raw_meta.items():
            if k not in ("title", "category", "content") and k not in nested_meta:
                nested_meta[k] = v
        results.append(
            {
                "id": match["id"],
                "title": raw_meta.get("title", ""),
                "category": raw_meta.get("category", "general"),
                "content": raw_meta.get("content", ""),
                "metadata": nested_meta,
                "score": round(float(match["score"]), 4),
            }
        )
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
        id_map = {str(r["id"]): r for r in results}
        ordered = [id_map[str(i)] for i in reranked.ordered_ids if str(i) in id_map]
        remaining = [r for r in results if str(r["id"]) not in {str(i) for i in reranked.ordered_ids}]
        results = (ordered + remaining)[:top_k]
    return results[:top_k]

