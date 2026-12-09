"""Gemini structured generation client for grounded policy answers."""

from __future__ import annotations

from functools import lru_cache
import json
import os
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import httpx

from dotenv import load_dotenv
from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.errors import ModelProviderError


TRANSIENT = (TimeoutError, genai_errors.APIError, httpx.TimeoutException, httpx.ConnectError)

SYSTEM_PROMPT = """1. You are a policy assistant for Kestrel Nova Ltd. Answer questions strictly using the policy excerpts provided below. Do not use any knowledge from outside these excerpts.
Rules:
If the excerpts contain an answer, set answered=true and answer in one or two clear sentences.
2. If the excerpts do NOT contain an answer, set answered=false, leave answer empty, and return an empty citations array. Do not guess.
3. Every fact in your answer must be supported by a citation. A citation has:
doc_id: the document identifier provided with the excerpt
section: the section number, digits only (e.g. "4")
quote: a verbatim excerpt from that section. Copy the text EXACTLY as it appears, preserving bold markers (**) and all punctuation.
4. If the question asks two things (indicated by "and" or multiple sentences), answer BOTH and cite each part separately.
5. Never invent citations. If you cannot find an exact quote to support a claim, do not make that claim.
6. If the question has multiple parts and the excerpts contain an answer for some parts but not others, 
answer the parts you CAN support with citations, set answered=true, and state in the answer text which part could not be
found. Do not refuse the whole question because one part is missing.

Retrieved excerpts:
{chunks}

Question: {question}"""

RETRY_INSTRUCTION = (
    "\n\nYour previous citation did not appear verbatim in the source section. "
    "Try again and copy the quote character-for-character."
)

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answered": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "section": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["doc_id", "section", "quote"],
            },
        },
    },
    "required": ["answered", "answer", "citations"],
}


# class ModelProviderError(RuntimeError):
#     """Raised when the Gemini API fails or times out after retry."""


def _format_excerpts(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks cleanly with doc_id and section metadata."""
    formatted: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        doc_id = chunk.get("doc_id", "")
        section = chunk.get("section_number", chunk.get("section", ""))
        title = chunk.get("section_title", "")
        text = chunk.get("text", "")
        header = f"[Excerpt {idx} | doc_id={doc_id} | section={section}"
        if title:
            header += f" | title={title}"
        header += "]"
        formatted.append(f"{header}\n{text}")
    return "\n\n".join(formatted)


@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    api_key = GEMINI_API_KEY
    http_options = types.HttpOptions(timeout=25000)  # 25s per attempt
    if api_key:
        return genai.Client(api_key=api_key, http_options=http_options)
    return genai.Client(http_options=http_options)


def call(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    retry_note: bool = False,
    # model: str = os.getenv("GEMINI_MODEL"),
    model: str = GEMINI_MODEL
) -> dict[str, Any]:
    """Call Gemini with structured JSON output; retries transient errors once."""
    prompt = SYSTEM_PROMPT.format(
        chunks=_format_excerpts(chunks),
        question=question,
    )
    if retry_note:
        prompt += RETRY_INSTRUCTION

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA,
        temperature=0.0,
    )

    client = _get_client()
    response = None
    BACKOFFS = [1, 2, 4]
    for attempt, backoff in enumerate(BACKOFFS + [None]):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            break
        except TRANSIENT as exc:
            if backoff is None:
                raise ModelProviderError(f"model provider unavailable: {type(exc).__name__}: {exc}") from exc
            time.sleep(backoff)

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise ModelProviderError("model provider unavailable")

    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object response from model.")

    return {
        "answered": bool(parsed.get("answered", False)),
        "answer": str(parsed.get("answer", "")),
        "citations": list(parsed.get("citations") or []),
    }