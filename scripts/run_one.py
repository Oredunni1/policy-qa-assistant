"""Run a single question end-to-end against real Gemini and print full JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src.answer import GroundingError, answer
from src.generate import ModelProviderError
from src.ingest import ingest_policies
from src.retrieve import build_index


def _resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent.parent, Path.cwd()):
        if (candidate / "policies").exists() and (candidate / "src").exists():
            return candidate
    return here.parent.parent


def main() -> None:
    load_dotenv()
    root = _resolve_project_root()

    parser = argparse.ArgumentParser(
        description="Run one question through ingest -> retrieve -> generate -> verify."
    )
    parser.add_argument("question", help="Question text to evaluate.")
    parser.add_argument(
        "--policies-dir",
        type=Path,
        default=root / "policies",
        help="Path to policies directory.",
    )
    args = parser.parse_args()

    chunks = ingest_policies(args.policies_dir)
    index = build_index(chunks)

    try:
        response = answer(args.question, index)
        print(json.dumps(response.model_dump(), indent=2, ensure_ascii=False))
    except GroundingError as exc:
        print(
            json.dumps(
                {"status": 500, "error": exc.error, "question": args.question},
                indent=2,
                ensure_ascii=False,
            )
        )
        raise SystemExit(1) from exc
    except ModelProviderError as exc:
        print(
            json.dumps(
                {"status": 500, "error": str(exc), "question": args.question},
                indent=2,
                ensure_ascii=False,
            )
        )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()