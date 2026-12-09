"""Build the topic registry from filtered chunks.

The registry is the bridge between Stage 1 and the retrieval layer. Each row
is one master label / topic, with:

* ``description``           — pipe-separated, bracket-per-source-document
* ``chunk_ids``             — bracket-per-source-document
* ``summarized_description``— concatenated chunk descriptions
* ``source_docs``           — pipe-separated document names
* ``qna``                   — JSON object keyed by source document

This matches the shape consumed by ``retrieval_layer.build_index``.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def _group_by_label(chunks: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        label = str(chunk.get("master_label") or "General").strip()
        groups.setdefault(label, []).append(chunk)
    return groups


def _doc_order(chunks: list[dict[str, Any]]) -> list[str]:
    order: list[str] = []
    for chunk in chunks:
        doc = str(chunk.get("source_doc") or "document.pdf")
        if doc not in order:
            order.append(doc)
    return order


def _bracket_groups(chunks: list[dict[str, Any]], docs: list[str], key: str) -> str:
    brackets = []
    for doc in docs:
        values = [str(chunk.get(key, "")) for chunk in chunks if chunk.get("source_doc") == doc]
        values = [value for value in values if value]
        brackets.append("[" + ", ".join(values) + "]")
    return " | ".join(brackets)


def _description_brackets(chunks: list[dict[str, Any]], docs: list[str]) -> str:
    brackets = []
    for doc in docs:
        descriptions: list[str] = []
        for chunk in chunks:
            if chunk.get("source_doc") != doc:
                continue
            description = str(chunk.get("description") or "").strip()
            if description and description not in descriptions:
                descriptions.append(description)
        brackets.append("[" + " | ".join(descriptions) + "]")
    return " | ".join(brackets)


def _top_keywords(chunks: list[dict[str, Any]], limit: int = 12) -> str:
    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    for chunk in chunks:
        for keyword in chunk.get("keywords") or []:
            keyword = str(keyword).strip().lower()
            if not keyword:
                continue
            counts[keyword] += 1
            first_seen.setdefault(keyword, len(first_seen))
    ranked = sorted(counts, key=lambda word: (-counts[word], first_seen[word]))
    return ", ".join(ranked[:limit])


def _summarized(chunks: list[dict[str, Any]], label: str) -> str:
    parts: list[str] = []
    for chunk in chunks:
        section = str(chunk.get("section_header") or "").strip()
        description = str(chunk.get("description") or "").strip()
        text = f"{section}. {description}" if section else description
        if text and text not in parts:
            parts.append(text)
    joined = " ".join(parts)
    return joined[:4000]


def build_registry(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, group in _group_by_label(chunks).items():
        docs = _doc_order(group)
        chunk_ids = [str(chunk.get("chunk_id", "")) for chunk in group]
        qna: dict[str, list[dict[str, Any]]] = {}
        for chunk in group:
            doc = str(chunk.get("source_doc") or "document.pdf")
            pairs = chunk.get("qna") or []
            if pairs:
                qna.setdefault(doc, []).extend(pairs)

        summarized = _summarized(group, label)
        rows.append(
            {
                "master_label": label,
                "description": _description_brackets(group, docs),
                "summarized_description": summarized,
                "keywords": _top_keywords(group),
                "source_docs": " | ".join(docs),
                "chunk_ids": _bracket_groups(group, docs, "chunk_id"),
                "n_chunks": len(chunk_ids),
                "qna": json.dumps(qna, ensure_ascii=False) if qna else "",
                "status": "pending",
                "priority": 1,
                "created_at": _utc_now(),
                "completed_at": "",
                "grounded_summary": summarized,
                "significance_level": "informational",
                # Helpful for the nested taxonomy builder; not written to CSV.
                "_docs": docs,
                "_chunk_groups": [
                    [str(chunk.get("chunk_id", "")) for chunk in group if chunk.get("source_doc") == doc]
                    for doc in docs
                ],
            }
        )

    rows.sort(key=lambda row: (-int(row["n_chunks"]), row["master_label"].lower()))
    return rows


_CSV_FIELDS = [
    "master_label",
    "description",
    "summarized_description",
    "keywords",
    "source_docs",
    "chunk_ids",
    "n_chunks",
    "qna",
    "status",
    "priority",
    "created_at",
    "completed_at",
    "grounded_summary",
    "significance_level",
]


def save_registry(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def print_summary(rows: list[dict[str, Any]] | None = None) -> dict[str, int]:
    rows = rows or []
    summary = {
        "topics": len(rows),
        "chunks": sum(int(row.get("n_chunks", 0)) for row in rows),
    }
    return summary


def build_and_save(
    chunks: list[dict[str, Any]], output_path: str | Path
) -> tuple[list[dict[str, Any]], Path]:
    rows = build_registry(chunks)
    path = save_registry(rows, output_path)
    return rows, path
