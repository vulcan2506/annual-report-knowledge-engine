"""Stage 1: PDF -> structured markdown -> JSONL tables -> filtered chunks/taxonomy.

This package mirrors the reference ``Stage 1`` pipeline used by the research
codebase, but keeps the extraction backend PyMuPDF-only:

    PyMuPDF reading-order elements
        -> per-page markdown (headings, prose, pipe-delimited tables)
        -> structural chunking (tables stay atomic)
        -> markdown table -> JSONL (one object per row, header keys)
        -> rectification / enrichment / labels / quality filter
        -> topic_registry.csv + enterprise_nested_topics.json
"""

from .main import process_pdf  # noqa: F401
