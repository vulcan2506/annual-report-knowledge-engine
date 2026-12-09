"""Chunking that keeps tables atomic and carries section + page metadata."""

from __future__ import annotations

import re
from typing import Any

MAX_TEXT_CHARS = 1200

# Headings that identify a *major* section. Sub-labels such as "Expenses" or
# "Current assets" must not overwrite the statement title they sit inside.
_MAJOR_HINTS = (
    "statement of profit and loss",
    "statement of financial position",
    "balance sheet",
    "cash flow statement",
    "statement of cash flows",
    "notes to the",
    "notes forming part",
    "management discussion",
    "directors' report",
    "independent auditor",
    "auditor",
    "segment",
    "key financial",
    "corporate overview",
    "business review",
    "risk management",
    "corporate governance",
    "financial statements",
)


def _is_major_heading(text: str) -> bool:
    lowered = " ".join(text.split()).lower()
    return any(hint in lowered for hint in _MAJOR_HINTS)


def _table_text(header: list[list[str]], rows: list[list[str]], page: int) -> str:
    parts = [f"[Financial table | page {page}]"]
    for row in header:
        parts.append(" | ".join(cell.strip() for cell in row).strip())
    if header:
        width = max(len(r) for r in header)
        parts.append(" | ".join(["---"] * width))
    for row in rows:
        parts.append(" | ".join(cell.strip() for cell in row).strip())
    return "\n".join(parts)


def _base_chunk(
    doc_id: str,
    idx: int,
    kind: str,
    section: str,
    subsection: str,
    scope: str,
    page_start: int,
    page_end: int,
) -> dict[str, Any]:
    return {
        "id": f"{doc_id}_c{idx:05d}",
        "type": kind,
        "section": section,
        "subsection": subsection,
        "scope": scope,
        "page_start": page_start,
        "page_end": page_end,
    }


def build_chunks(elements: list[dict[str, Any]], doc_id: str) -> list[dict[str, Any]]:
    """Walk reading-order elements and emit retrieval chunks.

    * Tables are never split, so a row and its year columns stay together.
    * Text is packed up to MAX_TEXT_CHARS, and a new chunk starts whenever the
      section header or a table interrupts the flow.
    * Each chunk records the active major section, sub-section, and page span.
    """
    chunks: list[dict[str, Any]] = []
    section = "Document"
    subsection = ""
    scope = ""
    buffer: list[str] = []
    buffer_pages: list[int] = []

    def flush() -> None:
        nonlocal buffer, buffer_pages
        if not buffer:
            return
        text = "\n".join(buffer).strip()
        if len(text) >= 40:
            chunk = _base_chunk(
                doc_id,
                len(chunks),
                "text",
                section,
                subsection,
                scope,
                min(buffer_pages),
                max(buffer_pages),
            )
            chunk["text"] = text
            chunks.append(chunk)
        buffer = []
        buffer_pages = []

    for element in elements:
        kind = element["kind"]

        if kind == "heading":
            flush()
            heading = " ".join(element["text"].split())
            if _is_major_heading(heading):
                lowered = heading.lower()
                has_standalone = "standalone" in lowered
                has_consolidated = "consolidated" in lowered
                if has_standalone and not has_consolidated:
                    scope = "Standalone"
                elif has_consolidated and not has_standalone:
                    scope = "Consolidated"
                section = heading
                subsection = ""
            else:
                subsection = heading
            continue

        if kind == "table":
            flush()
            text = _table_text(
                element.get("header", []), element["rows"], element["page"]
            )
            if section and section != "Document":
                text = f"{section}\n{text}"
            if scope:
                text = f"[Scope: {scope}]\n{text}"
            chunk = _base_chunk(
                doc_id,
                len(chunks),
                "table",
                section,
                subsection,
                scope,
                element["page"],
                element["page"],
            )
            chunk["header"] = element.get("header", [])
            chunk["rows"] = element["rows"]
            chunk["text"] = text
            chunks.append(chunk)
            continue

        buffer.append(element["text"])
        buffer_pages.append(element["page"])
        if sum(len(part) for part in buffer) >= MAX_TEXT_CHARS:
            flush()

    flush()
    return chunks
