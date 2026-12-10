"""
Provider-neutral LLM entry point. Mirrors the vector-backend dispatchers: callers pass
`provider` (or set LLM_PROVIDER) and get the same return contract from every provider.

Embeddings are not dispatched here: Claude has no embedding model, so every store keeps
using Gemini's embed_text() (768 dims).
"""
import os
from typing import Type, TypeVar

from pydantic import BaseModel

from helper.claude_helper import call_claude
from helper.gemini_helper import DEFAULT_SYSTEM_ROLE, call_gemini

LLM_PROVIDERS = ("gemini", "claude")

T = TypeVar("T", bound=BaseModel)


def select_llm_provider(provider: str | None = None) -> str:
    """Returns the explicit provider, else $LLM_PROVIDER, else 'gemini'."""
    resolved = (provider or os.getenv("LLM_PROVIDER") or "gemini").lower()
    if resolved not in LLM_PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{resolved}'. Expected one of: {', '.join(LLM_PROVIDERS)}")
    return resolved


def call_llm(
    prompt: str,
    system_instruction: str = DEFAULT_SYSTEM_ROLE,
    temperature: float = 0.2,
    model: str | None = None,
    response_schema: Type[T] | None = None,
    provider: str | None = None,
    history: list[dict] | None = None,
) -> str | T:
    """Routes to call_gemini() or call_claude(). `model` overrides that provider's fallback list.

    `history` is the conversation so far as [{"role": "user" | "assistant", "content": str}], oldest first;
    `prompt` is the new user turn.
    """
    if select_llm_provider(provider) == "claude":
        return call_claude(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            model=model,
            response_schema=response_schema,
            history=history,
        )
    return call_gemini(
        prompt=prompt,
        system_instruction=system_instruction,
        temperature=temperature,
        model=model,
        response_schema=response_schema,
        history=history,
    )
