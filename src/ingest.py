"""Ingest Markdown policy documents from policies/ into top-level section chunks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict

SECTION_HEADING_RE = re.compile(r"^## (\d+)\.\s+(.+)$", re.MULTILINE)
ANY_H2_RE = re.compile(r"^##\s+.+$", re.MULTILINE)


class PolicyChunk(TypedDict):
    doc_id: str
    section_number: str
    section_title: str
    text: str


def find_unnumbered_h2_headings(raw_text: str) -> list[str]:
    """Return any '## ...' lines that do not match '^## (\\d+)\\.\\s+(.+)$'."""
    unnumbered: list[str] = []
    for match in ANY_H2_RE.finditer(raw_text):
        line = match.group(0)
        if not SECTION_HEADING_RE.match(line):
            unnumbered.append(line)
    return unnumbered


def parse_policy_text(
    doc_id: str,
    raw_text: str,
    flag_unnumbered_h2: bool = True,
) -> list[PolicyChunk]:
    """Split a policy Markdown string into chunks on top-level '## N. Title' headings.

    Preserves raw substrings verbatim from `raw_text`, skipping any content before
    the first matched `## N. Title` heading.
    """
    if flag_unnumbered_h2:
        for bad_heading in find_unnumbered_h2_headings(raw_text):
            print(
                f"WARNING [{doc_id}]: non-matching '##' heading found: {bad_heading!r}"
            )

    matches = list(SECTION_HEADING_RE.finditer(raw_text))
    if not matches:
        return []

    chunks: list[PolicyChunk] = []
    for idx, match in enumerate(matches):
        start_idx = match.start()
        end_idx = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)

        # Raw substring slice: keeps the heading line and everything until the next
        # matched '## N. Title' heading (or EOF) completely untouched.
        raw_chunk_text = raw_text[start_idx:end_idx]

        chunks.append(
            {
                "doc_id": doc_id,
                "section_number": match.group(1),
                "section_title": match.group(2).strip(),
                "text": raw_chunk_text,
            }
        )

    return chunks


def ingest_policies(
    policies_dir: Path,
    flag_unnumbered_h2: bool = True,
) -> list[PolicyChunk]:
    """Walk `policies_dir` (*.md) read-only and return all parsed section chunks."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    all_chunks: list[PolicyChunk] = []
    for md_path in sorted(policies_dir.glob("*.md")):
        raw_text = md_path.read_text(encoding="utf-8")
        doc_id = md_path.stem
        all_chunks.extend(
            parse_policy_text(
                doc_id=doc_id,
                raw_text=raw_text,
                flag_unnumbered_h2=flag_unnumbered_h2,
            )
        )
    return all_chunks