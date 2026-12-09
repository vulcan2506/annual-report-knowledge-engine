"""Stage 1 orchestrator.

Pipeline order mirrors the reference project:

    extract -> rectify -> enrich -> label -> normalize -> filter
            -> registry -> nested taxonomy

Artifacts written under ``<output_dir>``:

    chunks.json                     raw/enriched ingest cache
    filtered_chunks.json            high-quality, labeled retrieval chunks
    topic_registry.csv              one row per master label
    enterprise_nested_topics.json   parent/sub/topic taxonomy
    parent_relationship_clusters.json
    temp_md/table_<id>.md           raw markdown for each table chunk
    <doc>_Converted.md              page markdown for inspection
    profiles/<doc>.json             extraction profile
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from . import (
    enricher,
    ingest,
    label_normalizer,
    labeler,
    nested,
    qna,
    quality_filter,
    rectifier,
    registry,
)

log = logging.getLogger(__name__)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _safe_stem(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return text or "document"


def process_pdf(
    pdf_path: str | Path,
    output_dir: str | Path,
    *,
    source_doc: Optional[str] = None,
    quality_threshold: float = 0.70,
    use_keybert: bool = True,
    enable_qna: bool = True,
    qna_provider: Optional[str] = None,
    qna_max_chunks: Optional[int] = None,
) -> dict[str, Any]:
    """Run the full Stage 1 pipeline for one PDF and return a summary."""
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_doc = source_doc or pdf_path.name

    log.info("Stage 1: extracting %s", pdf_path.name)
    md_pages = ingest.extract_pdf_to_markdown(pdf_path)
    converted = output_dir / f"{_safe_stem(pdf_path.stem)}_Converted.md"
    converted.write_text(
        "\n\n".join(page["text"] for page in md_pages if page["text"].strip()),
        encoding="utf-8",
    )

    global_id = {"id": 0}
    chunks = ingest.process_single_pdf(
        pdf_path,
        output_dir,
        source_doc=source_doc,
        global_id=global_id,
    )

    log.info("Stage 1: rectifying %d chunks", len(chunks))
    chunks = rectifier.rectify(chunks)

    log.info("Stage 1: enriching")
    chunks = enricher.enrich_chunks(chunks, use_keybert=use_keybert)
    _write_json(output_dir / "chunks.json", chunks)

    log.info("Stage 1: labeling / normalizing")
    chunks = labeler.run_labeling(chunks)
    chunks = label_normalizer.normalize_labels(chunks)

    log.info("Stage 1: quality filter (threshold %.2f)", quality_threshold)
    filtered = quality_filter.run_filter(chunks, threshold=quality_threshold)

    log.info("Stage 1: synthetic Q&A generation")
    qna_summary = qna.generate_qna(
        filtered,
        output_dir=output_dir,
        provider_name=qna_provider,
        max_chunks=qna_max_chunks,
        enabled=enable_qna,
    )
    _write_json(output_dir / "filtered_chunks.json", filtered)

    log.info("Stage 1: registry + nested taxonomy")
    rows, registry_path = registry.build_and_save(
        filtered, output_dir / "topic_registry.csv"
    )
    taxonomy = nested.run_enterprise_pipeline(
        rows, output_dir / "enterprise_nested_topics.json"
    )
    nested.save_parent_clusters(
        taxonomy, output_dir / "parent_relationship_clusters.json"
    )

    profile = {
        "source_doc": source_doc,
        "pdf": str(pdf_path),
        "pages": len(md_pages),
        "chunks_total": len(chunks),
        "chunks_filtered": len(filtered),
        "tables": sum(1 for chunk in filtered if chunk.get("type") == "table"),
        "topics": len(rows),
        "parents": len(taxonomy.get("taxonomy", [])),
        "quality_threshold": quality_threshold,
        "qna": qna_summary,
    }
    _write_json(output_dir / "profiles" / f"{_safe_stem(source_doc)}.json", profile)

    summary = {
        **profile,
        "output_dir": str(output_dir),
        "registry_path": str(registry_path),
        "taxonomy_path": str(output_dir / "enterprise_nested_topics.json"),
    }
    _write_json(output_dir / "profile.json", summary)
    return summary
