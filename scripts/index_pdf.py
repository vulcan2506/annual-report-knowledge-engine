"""Index a PDF into the persistent document store (Stage 1 + retrieval index).

Usage:
    .venv/bin/python scripts/index_pdf.py /path/to/report.pdf --id my-report
    .venv/bin/python scripts/index_pdf.py report.pdf --no-qna --max-qna 0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_DIR, LLM_PROVIDER  # noqa: E402
from retrieval_layer.build_index import build as build_index  # noqa: E402
from stage1.main import process_pdf  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="Path to the annual report PDF")
    parser.add_argument("--id", dest="doc_id", help="Document id (default: filename stem)")
    parser.add_argument("--no-keybert", action="store_true", help="Use lexical keywords")
    parser.add_argument("--no-qna", action="store_true", help="Skip synthetic Q&A")
    parser.add_argument(
        "--max-qna",
        type=int,
        default=None,
        help="Optional cap on eligible chunks sent for Q&A (default: all)",
    )
    parser.add_argument(
        "--qna-provider",
        choices=("gemini", "openai", "anthropic"),
        help="Provider used for Q&A generation (defaults to LLM_PROVIDER)",
    )
    args = parser.parse_args()

    pdf = Path(args.pdf).expanduser().resolve()
    if not pdf.exists():
        print(f"Not found: {pdf}", file=sys.stderr)
        return 1

    doc_id = args.doc_id or pdf.stem.lower().replace(" ", "-")
    folder = DATA_DIR / doc_id
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf, folder / "source.pdf")
    output_dir = folder / "output"

    print(f"Stage 1: extracting {pdf.name} …")
    summary = process_pdf(
        pdf,
        output_dir,
        source_doc=pdf.name,
        use_keybert=not args.no_keybert,
        enable_qna=not args.no_qna,
        qna_provider=args.qna_provider,
        qna_max_chunks=args.max_qna,
    )

    print("Building retrieval index (BM25 + HNSW + Chroma) …")
    index_meta = build_index(output_dir)

    meta = {
        "doc_id": doc_id,
        "name": pdf.name,
        "status": "ready",
        "created": datetime.now(timezone.utc).isoformat(),
        "pages": summary["pages"],
        "chunks": summary["chunks_filtered"],
        "tables": summary["tables"],
        "topics": summary["topics"],
        "qna_pairs": (summary.get("qna") or {}).get("total_pairs", 0),
        "indexing_llm_provider": (
            (summary.get("qna") or {}).get("provider") or LLM_PROVIDER
        ),
        "indexing_llm_model": (summary.get("qna") or {}).get("model"),
        "indexing_llm_error": (summary.get("qna") or {}).get("provider_error"),
        "index_backend": index_meta.get("backend"),
        "index_counts": index_meta.get("counts", {}),
        "error": None,
    }
    with (folder / "meta.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(
        f"Indexed {summary['pages']} pages → "
        f"{summary['chunks_filtered']} filtered chunks "
        f"({summary['tables']} table chunks, {summary['topics']} topics, "
        f"{meta['qna_pairs']} Q&A pairs)"
    )
    print(f"Backend: {meta['index_backend']} | counts: {meta['index_counts']}")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
