"""BM25 lexical retrieval over ingested policy section chunks."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi

from src.ingest import ingest_policies

_ALNUM_RE = re.compile(r"[a-z0-9]+")
_STEMMER = PorterStemmer()

STOPWORDS: frozenset[str] = frozenset({
    "should",
    "what",
    "is",
    "the",
    "a",
    "in",
    "do",
    "who",
    "my",
    "needs",
    "that",
    "am",
    "i",
    "per",
    "on",
    "to",
})


@dataclass
class BM25Index:
    """In-memory BM25 index paired with the original policy chunks."""

    chunks: list[dict[str, Any]]
    bm25: BM25Okapi


def tokenise(text: str) -> list[str]:
    """Tokenise text consistently for both indexed chunks and search queries.

    Steps:
    1. Remove commas so formatted numbers like '80,000' stay '80000'.
    2. Lowercase and split on whitespace.
    3. Keep alphanumeric characters per token and drop punctuation-only tokens.
    4. Filter out stopwords and stem remaining tokens with PorterStemmer.
    """
    cleaned = text.replace(",", "").lower()
    tokens: list[str] = []
    for raw_tok in cleaned.split():
        alnum = "".join(_ALNUM_RE.findall(raw_tok))
        if not alnum or alnum in STOPWORDS:
            continue
        tokens.append(_STEMMER.stem(alnum))
    return tokens


def build_index(chunks: list[dict[str, Any]]) -> BM25Index:
    """Build a BM25Okapi index over policy chunks."""
    tokenised_chunks = [tokenise(str(chunk.get("text", ""))) for chunk in chunks]
    bm25 = BM25Okapi(tokenised_chunks)
    return BM25Index(chunks=chunks, bm25=bm25)


def search(
    index: BM25Index, query: str, k: int = 3
) -> list[tuple[dict[str, Any], float]]:
    """Return top-k (chunk, score) pairs ordered by descending BM25 score."""
    if k <= 0 or not index.chunks:
        return []

    query_tokens = tokenise(query)
    if not query_tokens:
        return []

    scores = index.bm25.get_scores(query_tokens)
    ranked_indices = sorted(
        range(len(index.chunks)),
        key=lambda idx: float(scores[idx]),
        reverse=True,
    )[:k]

    return [(index.chunks[idx], float(scores[idx])) for idx in ranked_indices]

if __name__ == "__main__":
    chunks = ingest_policies(Path("policies"))
    index = build_index(chunks)
    queries = [
        "hotel NGN 70,000 domestic",
        "approval expense above 50,000",
        "carry over unused days 31 March",
    ]
    for q in queries:
        print(f"\nQUERY: {q}")
        for chunk, score in search(index, q, k=3):
            print(f"  {chunk['doc_id']}#{chunk['section_number']}  score={score:.3f}")