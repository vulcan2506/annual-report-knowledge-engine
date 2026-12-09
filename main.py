"""Process one annual report into searchable, citation-ready artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from stage1.main import process_pdf


def process(pdf_path: str | Path, output_dir: str | Path, source_doc: str) -> dict:
    return process_pdf(
        pdf_path,
        output_dir,
        source_doc=source_doc,
        use_keybert=True,
        enable_qna=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Uploaded annual report PDF")
    parser.add_argument("output_dir", type=Path, help="Directory for extracted artifacts")
    parser.add_argument("source_doc", help="Display name for the source PDF")
    args = parser.parse_args()

    if not args.pdf.is_file():
        parser.error(f"PDF not found: {args.pdf}")

    process(args.pdf, args.output_dir, args.source_doc)


if __name__ == "__main__":
    main()
