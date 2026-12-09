"""RAG orchestration: retrieve -> generate -> chunk-level verify -> assemble AskResponse."""

from __future__ import annotations

from typing import Any

from src import generate
from src.retrieve import BM25Index, search
from src.schemas import AskResponse, Citation
from src.verify import quote_exists
from src.config import RETRIEVAL_K

REFUSAL_TEXT = "The policy documents do not contain information about this."


class GroundingError(RuntimeError):
    """Raised when answered=true lacks a non-empty answer or verified citations after retry."""

    def __init__(self, message: str = "could not ground citation") -> None:
        super().__init__(message)
        self.error = message


def _index_chunks_by_key(
    chunks: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id", ""))
        section = str(chunk.get("section_number", chunk.get("section", "")))
        if doc_id and section:
            lookup[(doc_id, section)] = chunk
    return lookup


def _verify_citations(
    raw_citations: Any,
    chunk_lookup: dict[tuple[str, str], dict[str, Any]],
) -> list[Citation]:
    """Keep only citations matching a retrieved (doc_id, section) chunk with verbatim quote."""
    if not isinstance(raw_citations, list):
        return []

    verified: list[Citation] = []
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        doc_id = str(item.get("doc_id", ""))
        section = str(item.get("section", ""))
        quote = str(item.get("quote", ""))

        target_chunk = chunk_lookup.get((doc_id, section))
        if target_chunk is None:
            continue

        chunk_text = str(target_chunk.get("text", ""))
        if not quote_exists(quote, chunk_text):
            continue

        verified.append(Citation(doc_id=doc_id, section=section, quote=quote))

    return verified


def _is_grounded(result: dict[str, Any], verified_citations: list[Citation]) -> bool:
    """Return True when an answered=true response has both non-empty answer text and citations."""
    answer_text = str(result.get("answer", "")).strip()
    return bool(answer_text) and len(verified_citations) > 0


def answer(question: str, index: BM25Index) -> AskResponse:
    """Retrieve k=5 chunks, generate via LLM, verify quotes per section, and assemble AskResponse."""
    retrieved_pairs = search(index, question, k=RETRIEVAL_K)
    chunks = [chunk for chunk, _score in retrieved_pairs]
    chunk_lookup = _index_chunks_by_key(chunks)

    result = generate.call(question, chunks, retry_note=False)

    if not bool(result.get("answered", False)):
        return AskResponse(
            question=question,
            answered=False,
            answer=REFUSAL_TEXT,
            citations=[],
        )

    valid_citations = _verify_citations(result.get("citations"), chunk_lookup)

    if not _is_grounded(result, valid_citations):
        retry_result = generate.call(question, chunks, retry_note=True)
        if not bool(retry_result.get("answered", False)):
            return AskResponse(
                question=question,
                answered=False,
                answer=REFUSAL_TEXT,
                citations=[],
            )
        valid_citations = _verify_citations(retry_result.get("citations"), chunk_lookup)
        if not _is_grounded(retry_result, valid_citations):
            raise GroundingError("could not ground citation")
        result = retry_result

    return AskResponse(
        question=question,
        answered=True,
        answer=str(result.get("answer", "")),
        citations=valid_citations,
    )