"""LLM dispatcher: routes call() to the configured provider."""

from __future__ import annotations
from typing import Any

from src.config import LLM_PROVIDER
from src.errors import ModelProviderError

__all__ = ["call", "ModelProviderError"]   # keep main.py's import working


def call(question: str, chunks: list[dict[str, Any]], *, retry_note: bool = False) -> dict[str, Any]:
    if LLM_PROVIDER == "groq":
        from src import generate_groq
        return generate_groq.call(question, chunks, retry_note=retry_note)
    if LLM_PROVIDER == "gemini":
        from src import generate_gemini
        return generate_gemini.call(question, chunks, retry_note=retry_note)
    raise ValueError(f"Unsupported LLM Provider {LLM_PROVIDER}")