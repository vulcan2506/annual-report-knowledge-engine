"""Ask a question against an indexed document.

Usage:
    .venv/bin/python scripts/ask.py my-report "What was revenue in FY2024?"
    .venv/bin/python scripts/ask.py my-report "..." --provider gemini
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, LLM_PROVIDER  # noqa: E402
from core.engine import AnswerEngine  # noqa: E402
from providers import get_provider  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("doc_id")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--provider", default=LLM_PROVIDER)
    args = parser.parse_args()

    folder = DATA_DIR / args.doc_id
    output = folder / "output"
    chunks_path = output / "filtered_chunks.json"
    if not chunks_path.exists():
        chunks_path = folder / "chunks.json"
    if not chunks_path.exists():
        print(f"No index found for {args.doc_id}", file=sys.stderr)
        return 1

    with chunks_path.open("r", encoding="utf-8") as fh:
        chunks = json.load(fh)

    index_dir = output / "index"
    question = " ".join(args.question)
    engine = AnswerEngine(
        chunks,
        get_provider(args.provider),
        index_dir=str(index_dir) if index_dir.exists() else None,
    )
    result = engine.answer(question)

    print(result["answer"])
    for citation in result["citations"]:
        print(f"\n--- page {citation['page']} [{citation['type']}] {citation['section']}")
        print(citation["excerpt"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
