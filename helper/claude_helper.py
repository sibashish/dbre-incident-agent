import logging
import os
import time
from typing import Type, TypeVar

import anthropic
from langsmith import traceable
from pydantic import BaseModel

from secret_resolver import env_secret

# Importing gemini_helper loads .env and attaches the shared telemetry log file handler
from helper.gemini_helper import DEFAULT_SYSTEM_ROLE

logger = logging.getLogger("claude_helper")

# Cheapest model first; Sonnet is only called if Haiku errors or refuses
DEFAULT_CLAUDE_MODELS = [
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
]

# Thinking is always on for these models; effort is the cost/latency lever (low | medium | high | xhigh | max)
DEFAULT_EFFORT = os.getenv("CLAUDE_EFFORT", "low")

T = TypeVar("T", bound=BaseModel)

_client: anthropic.Anthropic | None = None


class ClaudeResponseError(RuntimeError):
    """Raised when a response is unusable (refusal or truncated), so the next fallback model is tried."""


def _get_client() -> anthropic.Anthropic:
    # Created lazily so Gemini-only runs never need ANTHROPIC_API_KEY.
    # 30s timeout (thinking adds latency vs Gemini's 15s); one SDK retry, then our model fallback takes over.
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=env_secret("ANTHROPIC_API_KEY"), timeout=30.0, max_retries=1)
    return _client


@traceable(run_type="llm")
def call_claude(
    prompt: str,
    system_instruction: str = DEFAULT_SYSTEM_ROLE,
    temperature: float | None = None,
    model: str | None = None,
    response_schema: Type[T] | None = None,
    effort: str = DEFAULT_EFFORT,
    max_tokens: int = 16000,
    history: list[dict] | None = None,
) -> str | T:
    """
    Sends a prompt to Claude with the same contract as call_gemini():
    - Automatic model fallback (DEFAULT_CLAUDE_MODELS) on errors, refusals, and truncation
    - Optional Pydantic structured JSON output (response_schema)
    - File-based latency and token usage telemetry logging

    `temperature` is accepted for signature compatibility but ignored: current Claude models
    reject sampling parameters. Use `effort` to trade quality against cost and latency.
    `history` holds earlier turns as [{"role": "user" | "assistant", "content": str}], sent before `prompt`.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt variable cannot be empty.")

    models_to_try = [model] if model else DEFAULT_CLAUDE_MODELS

    for idx, current_model in enumerate(models_to_try):
        start_time = time.perf_counter()
        try:
            request = {
                "model": current_model,
                "max_tokens": max_tokens,
                "system": system_instruction,
                "messages": [*(history or []), {"role": "user", "content": prompt}],
                "output_config": {"effort": effort},
            }
            if response_schema is not None:
                response = _get_client().messages.parse(**request, output_format=response_schema)
            else:
                response = _get_client().messages.create(**request)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            logger.info(
                f"model={current_model} | latency={elapsed_ms:.0f}ms | "
                f"tokens_in={response.usage.input_tokens} | tokens_out={response.usage.output_tokens} | "
                f"effort={effort} | stop={response.stop_reason}"
            )

            if response.stop_reason == "refusal":
                category = response.stop_details.category if response.stop_details else None
                raise ClaudeResponseError(f"refusal (category={category})")
            if response.stop_reason == "max_tokens":
                raise ClaudeResponseError(f"output truncated at max_tokens={max_tokens}")

            if response_schema is not None:
                return response.parsed_output

            return "".join(block.text for block in response.content if block.type == "text")

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            if idx == len(models_to_try) - 1:
                logger.error(f"All fallback models failed. Last error on {current_model}: {e}")
                raise

            next_model = models_to_try[idx + 1]
            logger.warning(
                f"model={current_model} failed after {elapsed_ms:.0f}ms "
                f"({type(e).__name__}). Falling back to {next_model}..."
            )
            time.sleep(1)


def _web_search_result(blocks: list) -> dict:
    """Joins the text blocks and collects unique cited sources and search errors from a web search response."""
    text, sources, errors, seen = [], [], [], set()
    for block in blocks:
        if block.type == "text":
            text.append(block.text)
            for citation in getattr(block, "citations", None) or []:
                if citation.type == "web_search_result_location" and citation.url not in seen:
                    seen.add(citation.url)
                    sources.append({"url": citation.url, "title": citation.title})
        elif block.type == "web_search_tool_result" and not isinstance(block.content, list):
            # Search errors arrive inside a 200 response as one error object instead of a result list
            errors.append(block.content.error_code)
    return {"text": "".join(text), "sources": sources, "errors": errors}


def call_claude_web_search(
    prompt: str,
    system_instruction: str = DEFAULT_SYSTEM_ROLE,
    allowed_domains: list[str] | None = None,
    max_uses: int = 3,
    model: str | None = None,
    effort: str = DEFAULT_EFFORT,
    max_tokens: int = 16000,
    max_continuations: int = 3,
) -> dict:
    """
    One Claude turn with the basic web search server tool (web_search_20250305: Claude calls search
    directly, no dynamic filtering). Returns {"text", "sources": [{"url", "title"}], "errors"}.

    Searches cost $10 per 1,000 on top of tokens, so `max_uses` caps them per turn. A paused long
    turn (stop_reason "pause_turn") is continued by sending the paused assistant message back.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt variable cannot be empty.")
    tool = {"type": "web_search_20250305", "name": "web_search", "max_uses": max_uses}
    if allowed_domains:
        tool["allowed_domains"] = list(allowed_domains)

    models_to_try = [model] if model else DEFAULT_CLAUDE_MODELS
    for idx, current_model in enumerate(models_to_try):
        start_time = time.perf_counter()
        try:
            messages = [{"role": "user", "content": prompt}]
            blocks = []
            for _ in range(max_continuations + 1):
                response = _get_client().messages.create(
                    model=current_model,
                    max_tokens=max_tokens,
                    system=system_instruction,
                    messages=messages,
                    tools=[tool],
                    output_config={"effort": effort},
                )
                server_use = getattr(response.usage, "server_tool_use", None)
                logger.info(
                    f"model={current_model} | web_search_requests={getattr(server_use, 'web_search_requests', 0)} | "
                    f"tokens_in={response.usage.input_tokens} | tokens_out={response.usage.output_tokens} | "
                    f"stop={response.stop_reason}"
                )
                if response.stop_reason == "refusal":
                    raise ClaudeResponseError("refusal")
                if response.stop_reason == "max_tokens":
                    raise ClaudeResponseError(f"output truncated at max_tokens={max_tokens}")
                blocks.extend(response.content)
                if response.stop_reason != "pause_turn":
                    break
                messages = messages + [{"role": "assistant", "content": response.content}]
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.info(f"model={current_model} | web search turn latency={elapsed_ms:.0f}ms")
            return _web_search_result(blocks)

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            if idx == len(models_to_try) - 1:
                logger.error(f"All fallback models failed for web search. Last error on {current_model}: {e}")
                raise
            logger.warning(
                f"model={current_model} web search failed after {elapsed_ms:.0f}ms "
                f"({type(e).__name__}). Falling back to {models_to_try[idx + 1]}..."
            )
            time.sleep(1)
