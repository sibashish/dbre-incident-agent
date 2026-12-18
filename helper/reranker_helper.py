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

from langsmith import traceable

logger = logging.getLogger("reranker_helper")

# Model, pinned revision and fetch size come from config/default.yaml (reranker section).
# v2-m3 over base: on the golden set it ranked the right ticket first in 14/14 cases (base 13/14)
# and a wrong-engine ticket first in 1/6 trap cases (base 3/6)

_models: dict[tuple[str, str | None], object] = {}


def is_reranker_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def is_reranker_enabled(enabled: bool) -> bool:
    """On when the config asks for it and sentence-transformers is installed (otherwise retrieval runs without it)."""
    return enabled and is_reranker_installed()


def to_reranker_label(enabled: bool, model_name: str, revision: str | None) -> str:
    """Identifies the reranker in eval results, e.g. 'BAAI/bge-reranker-v2-m3@953dc6f', or 'off'."""
    if not is_reranker_enabled(enabled):
        return "off"
    return f"{model_name}@{revision[:7]}" if revision else model_name


def _load_model(model_name: str, revision: str | None):
    """Loads the cross-encoder once per process and model (a few seconds when cached)."""
    key = (model_name, revision)
    if key not in _models:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep the interactive CLI's stdout clean
        from sentence_transformers import CrossEncoder

        start_time = time.perf_counter()
        _models[key] = CrossEncoder(model_name, revision=revision)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(f"reranker_model={model_name} | revision={revision} | device={_models[key].device} | load={elapsed_ms:.0f}ms")
    return _models[key]


def _hit_text(hit: dict) -> str:
    """Text the cross-encoder reads for a hit; the engine is included because it separates MySQL from PostgreSQL fixes."""
    engine = hit.get("metadata", {}).get("engine")
    title = f"{hit['title']} ({engine})" if engine else hit["title"]
    return f"{title}. {hit['content']}"


@traceable(run_type="chain")
def rerank_with_cross_encoder(query: str, hits: list[dict], top_k: int, model_name: str, revision: str | None) -> list[dict]:
    """Scores each (query, hit) pair, adds 'rerank_score' (0-1), and returns the best top_k, best first."""
    if not hits:
        return hits
    start_time = time.perf_counter()
    scores = _load_model(model_name, revision).predict([(query, _hit_text(h)) for h in hits], show_progress_bar=False)
    for hit, score in zip(hits, scores):
        hit["rerank_score"] = round(float(score), 4)
    ranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_k]
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    logger.info(
        f"rerank | in={len(hits)} | out={len(ranked)} | latency={elapsed_ms:.0f}ms | "
        f"top={ranked[0]['rerank_score']} | query='{query[:35]}...'"
    )
    return ranked
