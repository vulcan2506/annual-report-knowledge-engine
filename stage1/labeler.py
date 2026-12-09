"""Deterministic master-label assignment.

The reference pipeline labels each chunk with an LLM and then normalizes the
labels into topic names. For annual reports the section header is already a
strong, auditable label, so this stage derives labels from it and only falls
back to the first table row / keywords when the header is generic.
"""

from __future__ import annotations

import re
from typing import Any

_GENERIC = {
    "",
    "introduction / front matter",
    "document",
    "table",
    "contents",
    "index",
}

_PREFIX_RE = re.compile(r"^\s*(?:note\s+)?\d+(?:\.\d+)*[.)]?\s+", re.IGNORECASE)


def _clean_label(value: str) -> str:
    text = re.sub(r"\*\*|__", "", str(value or ""))
    text = re.sub(r"\s*\(Table\)\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\(Cont\.\)\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" :-–—")
    return text


def _first_row_label(chunk: dict[str, Any]) -> str:
    rows = chunk.get("rows") or []
    header = chunk.get("header") or []
    if not rows:
        return ""
    # Prefer the first column, since annual-report tables put the line item
    # there and the remaining columns are note/year/value cells.
    return _clean_label(str(rows[0][0]) if rows[0] else "")


def _label_for(chunk: dict[str, Any]) -> str:
    section = _clean_label(chunk.get("section_header", ""))
    scope = chunk.get("scope", "")
    base = _PREFIX_RE.sub("", section).strip()

    if base.lower() in _GENERIC:
        base = _first_row_label(chunk)

    if not base:
        keywords = chunk.get("keywords") or []
        base = " / ".join(keywords[:2]) if keywords else "General"

    if scope and scope.lower() not in base.lower():
        # Keep standalone/consolidated topics separate; their numbers differ.
        base = f"{scope} {base}"

    base = re.sub(r"\s+", " ", base).strip()
    return base[:110]


def run_labeling(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for chunk in chunks:
        if not chunk.get("master_label"):
            chunk["master_label"] = _label_for(chunk)
    return chunks


def unload() -> None:  # parity with the reference API
    return None
