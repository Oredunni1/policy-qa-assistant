"""Groq structured generation client (JSON Object Mode)."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
from groq import (
    APIConnectionError, APITimeoutError, APIStatusError, RateLimitError, Groq,
)

from src.config import GROQ_API_KEY, GROQ_MODEL
from src.errors import ModelProviderError
from src.generate_gemini import RESPONSE_SCHEMA, SYSTEM_PROMPT, RETRY_INSTRUCTION

TRANSIENT = (RateLimitError, APIStatusError, APITimeoutError, APIConnectionError, httpx.TimeoutException)
BACKOFFS = [1, 2, 4]

_CLIENT: Groq | None = None

def _get_client() -> Groq:
    global _CLIENT
    if _CLIENT is None:
        if not GROQ_API_KEY:
            raise ModelProviderError("GROQ_API_KEY not configured")
        _CLIENT = Groq(api_key=GROQ_API_KEY, timeout=25.0)
    return _CLIENT


def call(question: str, chunks: list[dict[str, Any]], *, retry_note: bool = False) -> dict[str, Any]:
    # Reuse Gemini's excerpt formatter and prompt rules, then append the schema
    # (JSON Object Mode doesn't enforce schema, so instructions must be in prompt).
    from src.generate_gemini import _format_excerpts
    schema_json = json.dumps(RESPONSE_SCHEMA)
    system = (
        SYSTEM_PROMPT.format(chunks=_format_excerpts(chunks), question=question)
        + f"\n\nRespond ONLY with a JSON object matching this schema: {schema_json}"
    )
    if retry_note:
        system += RETRY_INSTRUCTION

    client = _get_client()
    response = None
    for attempt, backoff in enumerate(BACKOFFS + [None]):
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": question},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_completion_tokens=2048,        # was 1024 — reasoning eats this
                reasoning_effort="low",
            )
            break
        except TRANSIENT as exc:
            if backoff is None:
                raise ModelProviderError(f"model provider unavailable: {type(exc).__name__}: {exc}") from exc
            time.sleep(backoff)

    raw_text = response.choices[0].message.content if response and response.choices else None
    if not raw_text:
        raise ModelProviderError("model provider unavailable: empty response")

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ModelProviderError(f"model returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelProviderError("model returned non-object JSON")

    return {
        "answered": bool(parsed.get("answered", False)),
        "answer": str(parsed.get("answer", "")),
        "citations": list(parsed.get("citations") or []),
    }