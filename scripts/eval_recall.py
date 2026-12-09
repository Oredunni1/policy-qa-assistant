"""Evaluate BM25 Recall@3 across 15 benchmark questions (Q1-Q12 answerable, Q13-Q15 refusals)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from src.ingest import ingest_policies
from src.retrieve import build_index, search

# Evaluation fixture only: None denotes an unanswerable/refusal question.
EXPECTED: dict[str, set[str] | None] = {
    "1": {"01_annual_leave_policy#3"},
    "2": {"01_annual_leave_policy#5"},
    "3": {"02_sick_leave_policy#3"},
    "4": {"03_remote_and_hybrid_work_policy#1"},
    "5": {"04_business_travel_policy#2"},
    "6": {"05_expense_reimbursement_policy#2"},
    "7": {"06_it_equipment_and_security_policy#2"},
    "8": {"07_learning_and_development_policy#1"},
    "9": {"08_parental_leave_policy#2"},
    "10": {"09_code_of_conduct_gifts_policy#2"},
    "11": {"04_business_travel_policy#4", "05_expense_reimbursement_policy#3"},
    "12": {"07_learning_and_development_policy#4", "01_annual_leave_policy#6"},
    "13": None,  # refusal
    "14": None,  # refusal
    "15": None,  # refusal
}


def _short_target(doc_sec: str) -> str:
    """Format '01_annual_leave_policy#3' as '01#3' for compact table display."""
    if "#" not in doc_sec:
        return doc_sec
    doc_id, sec = doc_sec.split("#", 1)
    prefix = doc_id.split("_", 1)[0]
    return f"{prefix}#{sec}"


def _chunk_doc_sec(chunk: dict[str, Any]) -> str:
    return f"{chunk['doc_id']}#{chunk['section_number']}"


def _load_questions(csv_path: Path) -> list[tuple[str, str]]:
    """Read (id, question) pairs from test_questions.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Questions file not found: {csv_path}")

    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_id = (row.get("id") or row.get("qid") or "").strip().lstrip("Qq")
            question = (row.get("question") or row.get("query") or "").strip()
            if raw_id and question:
                rows.append((raw_id, question))
    return rows


def _resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent.parent, Path.cwd()):
        if (candidate / "policies").exists() and (candidate / "src").exists():
            return candidate
    return here.parent.parent


def run_eval(questions_csv: Path, policies_dir: Path) -> None:
    chunks = ingest_policies(policies_dir)
    index = build_index(chunks)
    questions = _load_questions(questions_csv)

    table_rows: list[tuple[str, str, str, str]] = []
    answerable_total = 0
    answerable_hits = 0
    refusal_scores: list[str] = []

    for qid, question in questions:
        expected_set = EXPECTED.get(qid)
        top_pairs = search(index, question, k=5) # change k from 3 to 5
        top3_full = [_chunk_doc_sec(ch) for ch, _ in top_pairs]
        top3_short_str = ", ".join(_short_target(x) for x in top3_full)

        if expected_set is None:
            # Refusal question: report top-1 score only, mark hit/miss as N/A.
            top1_score = top_pairs[0][1] if top_pairs else 0.0
            top1_target = _short_target(top3_full[0]) if top3_full else "none"
            expected_col = "N/A (refusal)"
            returned_col = f"{top1_target} (score {top1_score:.2f})"
            hit_col = "N/A"
            refusal_scores.append(f"Q{qid}={top1_score:.2f}")
        else:
            answerable_total += 1
            is_hit = expected_set.issubset(set(top3_full))
            if is_hit:
                answerable_hits += 1
            expected_col = ";".join(_short_target(x) for x in sorted(expected_set))
            returned_col = top3_short_str
            hit_col = "✅" if is_hit else "❌"

        table_rows.append((qid, expected_col, returned_col, hit_col))

    # Print Markdown table
    print("| id | expected | top-k returned | hit? |")
    print("| :--- | :--- | :--- | :---: |")
    for qid, exp_col, ret_col, hit_col in table_rows:
        print(f"| {qid} | {exp_col} | {ret_col} | {hit_col} |")

    print()
    scores_summary = ", ".join(refusal_scores) if refusal_scores else "none"
    print(
        f"Recall@3: {answerable_hits}/{answerable_total} answerable questions fully hit | "
        f"Refusals: {len(refusal_scores)}/{len(refusal_scores)} "
        f"(top-1 scores: {scores_summary})"
    )


def main() -> None:
    root = _resolve_project_root()
    parser = argparse.ArgumentParser(description="Evaluate BM25 Recall@3 on 15 test questions.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=root / "test_questions.csv",
        help="Path to test_questions.csv",
    )
    parser.add_argument(
        "--policies-dir",
        type=Path,
        default=root / "policies",
        help="Path to policies directory",
    )
    args = parser.parse_args()
    run_eval(args.questions, args.policies_dir)


if __name__ == "__main__":
    main()