"""Build the retrieval index after main.py has processed a report."""

from __future__ import annotations

import argparse
from pathlib import Path

from retrieval_layer.build_index import build


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Processed report artifacts")
    args = parser.parse_args()

    if not (args.output_dir / "filtered_chunks.json").is_file():
        parser.error(f"Run main.py first; filtered chunks not found in {args.output_dir}")

    build(args.output_dir)


if __name__ == "__main__":
    main()
