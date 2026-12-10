"""
Cross-encoder reranker (bge-reranker) for Jira runbook candidates, before the RelevanceCheck gate.

On by default (RERANKER=bge; RERANKER=off disables it). On the 22-ticket seed data it is the only thing that
ranks the right ticket first for every golden case (E-020 re-measurement). sentence-transformers (and PyTorch)
are imported lazily and are optional: without them the reranker is skipped, so the rest of the repo still runs;
install with `pip install -r requirements-reranker.txt`. The model weights
(~2 GB) download from the Hugging Face Hub on first use and are cached in ~/.cache/huggingface/.

Playbooks are not reranked: on the golden set both bge-reranker-base and v2-m3 ranked an acceptable
playbook first less often than vector search (see docs/rerankers-explained.md).
"""
import importlib.util
import logging
import os
import time

logger = logging.getLogger("reranker_helper")

# v2-m3 over base: on the golden set it ranked the right ticket first in 14/14 cases (base 13/14)
# and a wrong-engine ticket first in 1/6 trap cases (base 3/6)
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
# Pinned Hub commit, so a model update can't silently change eval baselines
DEFAULT_RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"

# Runbook candidates fetched from the vector store before reranking down to the gate's top 3
RERANK_FETCH_K = int(os.getenv("RERANK_FETCH_K", "9"))

_model = None


def is_reranker_requested() -> bool:
    return os.getenv("RERANKER", "bge").lower() == "bge"


def is_reranker_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def is_reranker_enabled() -> bool:
    """On unless RERANKER=off, or sentence-transformers isn't installed (then retrieval runs without it)."""
    return is_reranker_requested() and is_reranker_installed()


def _model_and_revision() -> tuple[str, str | None]:
    model_name = os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
    default_revision = DEFAULT_RERANKER_REVISION if model_name == DEFAULT_RERANKER_MODEL else None
    return model_name, os.getenv("RERANKER_REVISION", default_revision)


def to_reranker_label() -> str:
    """Identifies the reranker in eval results, e.g. 'BAAI/bge-reranker-base@2cfc18c', or 'off'."""
    if not is_reranker_enabled():
        return "off"
    model_name, revision = _model_and_revision()
    return f"{model_name}@{revision[:7]}" if revision else model_name


def _load_model():
    """Loads the cross-encoder once per process (a few seconds when cached)."""
    global _model
    if _model is None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep the interactive CLI's stdout clean
        from sentence_transformers import CrossEncoder

        model_name, revision = _model_and_revision()
        start_time = time.perf_counter()
        _model = CrossEncoder(model_name, revision=revision)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(f"reranker_model={model_name} | revision={revision} | device={_model.device} | load={elapsed_ms:.0f}ms")
    return _model


def _hit_text(hit: dict) -> str:
    """Text the cross-encoder reads for a hit; the engine is included because it separates MySQL from PostgreSQL fixes."""
    engine = hit.get("metadata", {}).get("engine")
    title = f"{hit['title']} ({engine})" if engine else hit["title"]
    return f"{title}. {hit['content']}"


def rerank_with_cross_encoder(query: str, hits: list[dict], top_k: int) -> list[dict]:
    """Scores each (query, hit) pair, adds 'rerank_score' (0-1), and returns the best top_k, best first."""
    if not hits:
        return hits
    start_time = time.perf_counter()
    scores = _load_model().predict([(query, _hit_text(h)) for h in hits], show_progress_bar=False)
    for hit, score in zip(hits, scores):
        hit["rerank_score"] = round(float(score), 4)
    ranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_k]
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    logger.info(
        f"rerank | in={len(hits)} | out={len(ranked)} | latency={elapsed_ms:.0f}ms | "
        f"top={ranked[0]['rerank_score']} | query='{query[:35]}...'"
    )
    return ranked
