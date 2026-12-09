"""Batch evaluation client hitting POST /ask for all questions and writing results.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import httpx
import time

DELAY_SECONDS = 2  # ~7.5 requests per minute, under most free-tier RPM limits
DEFAULT_API_URL = "http://localhost:8000/ask"
FIELDNAMES = [
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
]

# Populated after inspecting live outputs; start blank at run time.
MANUAL_REVIEW: dict[str, tuple[str, str]] = {}


def _resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent.parent, Path.cwd()):
        if (candidate / "src").exists() and (candidate / "policies").exists():
            return candidate
    return here.parent.parent


def _load_questions(csv_path: Path) -> list[tuple[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Questions CSV not found: {csv_path}")

    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = (row.get("id") or "").strip()
            question = (row.get("question") or "").strip()
            if qid and question:
                rows.append((qid, question))
    return rows


def _format_citations(raw_citations: Any) -> str:
    if not isinstance(raw_citations, list):
        return ""
    pairs: list[str] = []
    for item in raw_citations:
        if isinstance(item, dict):
            doc_id = str(item.get("doc_id", "")).strip()
            section = str(item.get("section", "")).strip()
            if doc_id and section:
                pairs.append(f"{doc_id}#{section}")
    return ";".join(pairs)


def _format_qid_log(qid: str) -> str:
    cleaned = qid.strip()
    if cleaned.lower().startswith("q"):
        return f"Q{cleaned[1:]}"
    return f"Q{cleaned}"


def run_batch(
    questions_csv: Path,
    output_csv: Path,
    api_url: str = DEFAULT_API_URL,
    timeout_seconds: float = 60.0,
) -> None:
    questions = _load_questions(questions_csv)
    output_rows: list[dict[str, str]] = []

    with httpx.Client(timeout=timeout_seconds) as client:
        for qid, question in questions:
            try:
                resp = client.post(api_url, json={"question": question})
            except httpx.RequestError as exc:
                err_msg = f"request error: {exc}"
                outcome, notes = MANUAL_REVIEW.get(qid, ("incorrect", f"API error: {err_msg}"))
                output_rows.append(
                    {
                        "id": qid,
                        "question": question,
                        "answered": "false",
                        "answer": err_msg,
                        "citations": "",
                        "outcome": outcome,
                        "notes": notes,
                    }
                )
                print(f"{_format_qid_log(qid)}: answered=False (0 citations)")
                time.sleep(DELAY_SECONDS)
                continue

            if resp.status_code != 200:
                try:
                    error_val = resp.json().get("error", f"HTTP {resp.status_code}")
                except (ValueError, AttributeError):
                    error_val = f"HTTP {resp.status_code}: {resp.text.strip()[:200] or 'no body'}"
                outcome, notes = MANUAL_REVIEW.get(qid, ("incorrect", f"API error: {error_val}"))
                output_rows.append({
                    "id": qid,
                    "question": question,
                    "answered": "false",
                    "answer": error_val,
                    "citations": "",
                    "outcome": outcome,
                    "notes": notes,
                })
                print(f"{_format_qid_log(qid)}: HTTP {resp.status_code}")
                time.sleep(DELAY_SECONDS)
                continue
            payload = resp.json()

            answered_bool = bool(payload.get("answered", False))
            answered_str = "true" if answered_bool else "false"
            answer_text = str(payload.get("answer", ""))
            raw_citations = payload.get("citations") or []
            citations_str = _format_citations(raw_citations)
            cit_count = len(raw_citations) if isinstance(raw_citations, list) else 0

            outcome, notes = MANUAL_REVIEW.get(qid, ("", ""))
            output_rows.append(
                {
                    "id": qid,
                    "question": question,
                    "answered": answered_str,
                    "answer": answer_text,
                    "citations": citations_str,
                    "outcome": outcome,
                    "notes": notes,
                }
            )
            print(f"{_format_qid_log(qid)}: answered={answered_bool} ({cit_count} citations)")
            time.sleep(DELAY_SECONDS)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(output_rows)


def main() -> None:
    root = _resolve_project_root()
    parser = argparse.ArgumentParser(
        description="Run test_questions.csv against POST /ask and write results.csv."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=root / "test_questions.csv",
        help="Path to input test_questions.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results.csv",
        help="Path to output results.csv",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_API_URL,
        help="POST /ask endpoint URL",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds",
    )
    args = parser.parse_args()
    run_batch(args.questions, args.output, api_url=args.url, timeout_seconds=args.timeout)


if __name__ == "__main__":
    main()