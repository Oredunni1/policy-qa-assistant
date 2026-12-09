"""Evaluate chunk counts, heading parity, and sample records for ingested policies."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import PolicyChunk, ingest_policies

GREP_LIKE_H2_RE = re.compile(r"^## [0-9]", re.MULTILINE)


def _resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent.parent, Path.cwd()):
        if (candidate / "policies").exists() or (candidate / "src").exists():
            return candidate
    return here.parent.parent


def _count_grep_headings(md_path: Path) -> int:
    raw_text = md_path.read_text(encoding="utf-8")
    return len(GREP_LIKE_H2_RE.findall(raw_text))


def print_counts_table(chunks: list[PolicyChunk], policies_dir: Path) -> None:
    """Print per-doc_id chunk counts, heading count comparison, and total."""
    counts_by_doc: dict[str, int] = {}
    for chunk in chunks:
        doc_id = chunk["doc_id"]
        counts_by_doc[doc_id] = counts_by_doc.get(doc_id, 0) + 1

    md_files = {p.stem: p for p in sorted(policies_dir.glob("*.md"))}
    all_doc_ids = sorted(set(counts_by_doc) | set(md_files))

    col_width = max([len(k) for k in all_doc_ids] + [len("TOTAL"), 40])
    for doc_id in all_doc_ids:
        count = counts_by_doc.get(doc_id, 0)
        label = "chunk" if count == 1 else "chunks"
        md_path = md_files.get(doc_id)
        if md_path is not None:
            h2_count = _count_grep_headings(md_path)
            status = "OK" if count == h2_count else f"MISMATCH (## [0-9]={h2_count})"
            print(f"{doc_id:<{col_width}} {count} {label}  [{status}]")
        else:
            print(f"{doc_id:<{col_width}} {count} {label}")

    total = len(chunks)
    total_label = "chunk" if total == 1 else "chunks"
    print(f"{'TOTAL':<{col_width}} {total} {total_label}")


def print_sample_chunks(chunks: list[PolicyChunk]) -> None:
    """Print JSON sample chunks for policy 01 section 3 and policy 05 section 3."""
    targets = [
        ("01_annual_leave_policy", "3"),
        ("05_expense_reimbursement_policy", "3"),
    ]
    samples: list[PolicyChunk] = []
    for target_doc, target_sec in targets:
        found = next(
            (
                c
                for c in chunks
                if c["doc_id"] == target_doc and c["section_number"] == target_sec
            ),
            None,
        )
        if found is not None:
            samples.append(found)
    print(json.dumps(samples, indent=2, ensure_ascii=False))


def main() -> None:
    project_root = _resolve_project_root()
    parser = argparse.ArgumentParser(
        description="Print chunk counts and sample chunks from ingested policy files."
    )
    parser.add_argument(
        "--policies-dir",
        type=Path,
        default=project_root / "policies",
        help="Path to the policies directory.",
    )
    parser.add_argument(
        "--print-samples",
        action="store_true",
        help="Print JSON sample chunks for 01_annual_leave_policy (sec 3) and 05_expense_reimbursement_policy (sec 3).",
    )
    args = parser.parse_args()

    chunks = ingest_policies(args.policies_dir, flag_unnumbered_h2=True)
    print_counts_table(chunks, args.policies_dir)

    if args.print_samples:
        print_sample_chunks(chunks)


if __name__ == "__main__":
    main()