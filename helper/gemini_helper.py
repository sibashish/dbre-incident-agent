import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Type, TypeVar
from dotenv import load_dotenv
from google import genai
from google.genai import types
import httpx2
from langsmith import traceable
from pydantic import BaseModel

from secret_resolver import env_secret

load_dotenv()

# Default paths are anchored to the repo root, so running from another folder doesn't scatter log or cache files
REPO_ROOT = Path(__file__).resolve().parent.parent

# Route all telemetry and SDK HTTP logs to a dedicated log file instead of stdout
LOG_FILE = os.getenv("GEMINI_LOG_FILE", str(REPO_ROOT / "gemini_telemetry.log"))

file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
)

# Attach FileHandler to root logger and prevent console spam
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.handlers.clear()
root_logger.addHandler(file_handler)

logger = logging.getLogger("gemini_helper")

# 15-second timeout (15,000 ms) so stalled requests fail fast and trigger fallback
client = genai.Client(
    api_key=env_secret("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=15_000),
)

DEFAULT_FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

# One embedding model only: vectors from different models live in different spaces, so a query
# embedded by a fallback model can't be compared with stored vectors. Transient errors are
# retried on the same model instead (EMBEDDING_RETRY_DELAYS).
DEFAULT_EMBEDDING_MODELS = [
    "gemini-embedding-001",
]

# Seconds to wait before each retry on a rate limit (429), server error (5xx) or timeout
EMBEDDING_RETRY_DELAYS = (2, 5, 10, 20)
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Same idea for a pinned LLM (GEMINI_MODEL): its free tier allows ~15 requests/minute and the API
# asks for ~30s waits, so these add up to ~37s before giving up
PINNED_MODEL_RETRY_DELAYS = (2, 5, 10, 20)

# On-disk cache of embeddings keyed by (model, dimensions, task_type, text). Embeddings are
# deterministic for a given key, so repeated eval runs and re-seeding cost no API calls
# (the free tier allows 1,000 embedding requests per day). Set EMBEDDING_CACHE=off to disable.
EMBEDDING_CACHE = os.getenv("EMBEDDING_CACHE", str(REPO_ROOT / ".cache" / "embeddings.sqlite3"))

_cache_local = threading.local()   # sqlite3 connections cannot cross threads, and LangGraph runs parallel nodes and tools in threads

DEFAULT_SYSTEM_ROLE = "You are a concise, accurate technical and analytical AI assistant."

T = TypeVar("T", bound=BaseModel)


def is_transient_error(error: Exception) -> bool:
    """Rate limits, server errors and timeouts usually pass, so the same model is worth retrying."""
    # A timeout comes through as httpx2.TimeoutException (no status code): one slow answer used to end a whole eval run
    return getattr(error, "code", None) in RETRYABLE_STATUS_CODES or isinstance(error, httpx2.TimeoutException)


@traceable(run_type="llm")
def call_gemini(
    prompt: str,
    system_instruction: str = DEFAULT_SYSTEM_ROLE,
    temperature: float = 0.2,
    model: str | None = None,
    response_schema: Type[T] | None = None,
    history: list[dict] | None = None,
) -> str | T:
    """
    Sends a dynamic prompt variable to Gemini with:
    - Automatic model fallback & timeout protection (GEMINI_MODEL pins one model, no fallback)
    - Optional Pydantic structured JSON output (response_schema)
    - File-based latency and token usage telemetry logging
    - Optional `history`: earlier turns as [{"role": "user" | "assistant", "content": str}], sent before `prompt`
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt variable cannot be empty.")

    contents = prompt
    if history:
        contents = [
            types.Content(role="model" if turn["role"] == "assistant" else "user", parts=[types.Part(text=turn["content"])])
            for turn in history
        ] + [types.Content(role="user", parts=[types.Part(text=prompt)])]

    # A pinned model (argument or GEMINI_MODEL) fails loudly instead of silently switching models
    pinned_model = model or os.getenv("GEMINI_MODEL")
    models_to_try = [pinned_model] if pinned_model else DEFAULT_FALLBACK_MODELS

    config_kwargs = {
        "system_instruction": system_instruction,
        "temperature": temperature,
    }
    if response_schema is not None:
        config_kwargs["response_mime_type"] = "application/json"
        config_kwargs["response_schema"] = response_schema

    # A pinned model has nothing to fall back to, so rate limits, server errors and timeouts retry it instead
    retry_delays = PINNED_MODEL_RETRY_DELAYS if pinned_model else ()

    for idx, current_model in enumerate(models_to_try):
        for attempt in range(len(retry_delays) + 1):
            start_time = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                elapsed_ms = (time.perf_counter() - start_time) * 1000

                usage = getattr(response, "usage_metadata", None)
                in_tokens = getattr(usage, "prompt_token_count", "N/A")
                out_tokens = getattr(usage, "candidates_token_count", "N/A")

                logger.info(
                    f"model={current_model} | latency={elapsed_ms:.0f}ms | "
                    f"tokens_in={in_tokens} | tokens_out={out_tokens}"
                )

                if response_schema is not None:
                    return response_schema.model_validate_json(response.text)

                return response.text

            except Exception as e:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                status_code = getattr(e, "code", None)
                if is_transient_error(e) and attempt < len(retry_delays):
                    delay = retry_delays[attempt]
                    logger.warning(
                        f"model={current_model} failed after {elapsed_ms:.0f}ms "
                        f"({type(e).__name__} {status_code}). Retrying same model in {delay}s..."
                    )
                    time.sleep(delay)
                    continue

                if idx == len(models_to_try) - 1:
                    logger.error(f"All fallback models failed. Last error on {current_model}: {e}")
                    raise

                next_model = models_to_try[idx + 1]
                logger.warning(
                    f"model={current_model} failed after {elapsed_ms:.0f}ms "
                    f"({type(e).__name__}). Falling back to {next_model}..."
                )
                time.sleep(1)
                break


def _embedding_cache_key(model: str, dimensions: int, task_type: str, text: str) -> str:
    return hashlib.sha256(f"{model}|{dimensions}|{task_type}|{text}".encode("utf-8")).hexdigest()


def _get_cache_conn() -> sqlite3.Connection | None:
    """One connection per thread."""
    if EMBEDDING_CACHE.lower() == "off":
        return None
    conn = getattr(_cache_local, "conn", None)
    if conn is None:
        os.makedirs(os.path.dirname(EMBEDDING_CACHE) or ".", exist_ok=True)
        conn = _cache_local.conn = sqlite3.connect(EMBEDDING_CACHE, timeout=10)
        conn.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, model TEXT, dims INTEGER, vector TEXT)")
    return conn


def _embedding_cache_get(key: str) -> list[float] | None:
    # Cache problems must never break embedding: log and fall through to the API
    try:
        conn = _get_cache_conn()
        row = conn.execute("SELECT vector FROM embeddings WHERE key = ?", (key,)).fetchone() if conn else None
        return json.loads(row[0]) if row else None
    except (sqlite3.Error, OSError, ValueError) as e:
        logger.warning(f"Embedding cache read failed ({type(e).__name__}: {e}); calling the API instead.")
        return None


def _embedding_cache_put(key: str, model: str, vector: list[float]) -> None:
    try:
        conn = _get_cache_conn()
        if conn:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO embeddings (key, model, dims, vector) VALUES (?, ?, ?, ?)",
                    (key, model, len(vector), json.dumps(list(vector))),
                )
    except (sqlite3.Error, OSError) as e:
        logger.warning(f"Embedding cache write failed ({type(e).__name__}: {e}).")


# The following is for converting text to vector
@traceable(run_type="embedding")
def embed_text(
    text: str,
    dimensions: int = 768,
    task_type: str = "SEMANTIC_SIMILARITY",
    model: str | None = None,
) -> list[float]:
    """Converts text into a numerical vector embedding (cached on disk), retrying rate limits and server errors."""
    if not text or not text.strip():
        raise ValueError("Input text for vectorization cannot be empty.")

    embedding_model = model or DEFAULT_EMBEDDING_MODELS[0]
    cache_key = _embedding_cache_key(embedding_model, dimensions, task_type, text)
    cached = _embedding_cache_get(cache_key)
    if cached is not None:
        logger.info(f"embed_model={embedding_model} | dims={len(cached)} | cache=hit")
        return cached

    for attempt in range(len(EMBEDDING_RETRY_DELAYS) + 1):
        start_time = time.perf_counter()
        try:
            response = client.models.embed_content(
                model=embedding_model,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=dimensions,
                ),
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            vector = response.embeddings[0].values

            logger.info(
                f"embed_model={embedding_model} | dims={len(vector)} | latency={elapsed_ms:.0f}ms"
            )
            _embedding_cache_put(cache_key, embedding_model, vector)
            return vector

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            status_code = getattr(e, "code", None)
            if not is_transient_error(e) or attempt == len(EMBEDDING_RETRY_DELAYS):
                logger.error(f"embed_model={embedding_model} failed after {attempt + 1} attempt(s): {e}")
                raise

            delay = EMBEDDING_RETRY_DELAYS[attempt]
            logger.warning(
                f"embed_model={embedding_model} failed after {elapsed_ms:.0f}ms "
                f"({type(e).__name__} {status_code}). Retrying in {delay}s..."
            )
            time.sleep(delay)
