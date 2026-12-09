"""Quote verification and normalization utilities for grounded policy citations."""

from __future__ import annotations

import re

_WHITESPACE_RE = re.compile(r"\s+")


def normalise(s: str) -> str:
    """Normalise text for verbatim quote matching.

    Removes '**', '#', and '-' literals, collapses whitespace runs to a single
    space, and strips leading/trailing whitespace without lowercasing or
    altering punctuation or single '*' / '_' characters.
    """
    cleaned = s.replace("**", "").replace("#", "").replace("-", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def quote_exists(quote: str, source: str) -> bool:
    """Return True if a non-empty quote appears in source after normalisation."""
    if not quote:
        return False
    return normalise(quote) in normalise(source)