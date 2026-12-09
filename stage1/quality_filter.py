"""Quality-threshold filter, mirroring Stage 1's ``quality_filter.py``.

Tables are kept even when their text score is low: a sparse financial table is
still the authoritative source for a number. Narrative fragments below the
threshold are dropped, as are duplicate chunks and obvious TOC/index pages.
"""

from __future__ import annotations

import re
from typing import Any

_NOISE_HEADERS = (
    "table of contents",
    "contents",
    "index",
    "page intentionally left blank",
)


def _is_noise(chunk: dict[str, Any]) -> bool:
    header = chunk.get("section_header", "").lower()
    if any(token in header for token in _NOISE_HEADERS):
        return True
    text = chunk.get("text", "").strip().lower()
    if text in ("", "none", "nil"):
        return True
    # A page of dot leaders is a TOC, not report content.
    if text.count("....") >= 3:
        return True
    return False


def run_filter(
    chunks: list[dict[str, Any]], threshold: float = 0.70
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()

    for chunk in chunks:
        if _is_noise(chunk):
            continue
        score = float(chunk.get("text_quality_score", 0.0) or 0.0)
        is_table = chunk.get("type") == "table"
        if not is_table and score < threshold:
            continue
        if is_table and score < 0.30:
            continue

        signature = re.sub(r"\s+", " ", chunk.get("text", "")).strip()
        if signature and signature in seen:
            continue
        seen.add(signature)
        kept.append(chunk)

    return kept
