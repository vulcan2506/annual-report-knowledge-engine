"""Normalize and de-duplicate master labels.

Two chunks that both say "Consolidated Statement of Profit and Loss" under
slightly different casing/punctuation must collapse to one topic, otherwise
the registry and nested taxonomy fragment the same statement into many topics.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


def _key(label: str) -> str:
    text = re.sub(r"\*\*|__", "", str(label or ""))
    text = re.sub(r"[\W_]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _display(label: str) -> str:
    text = re.sub(r"\*\*|__", "", str(label or ""))
    text = re.sub(r"\s+", " ", text).strip(" :-–—")
    return text


def normalize_labels(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = [_key(chunk.get("master_label", "")) for chunk in chunks]
    counts = Counter(key for key in keys if key)

    # Pick the most common (then longest) spelling as the canonical label.
    canonical: dict[str, str] = {}
    for chunk, key in zip(chunks, keys):
        if not key:
            continue
        candidate = _display(chunk.get("master_label", ""))
        current = canonical.get(key)
        if current is None:
            canonical[key] = candidate
        else:
            current_score = (counts[key], len(current))
            candidate_score = (counts[key], len(candidate))
            if candidate_score > current_score:
                canonical[key] = candidate

    for chunk, key in zip(chunks, keys):
        if key in canonical:
            chunk["master_label"] = canonical[key]
        elif not chunk.get("master_label"):
            chunk["master_label"] = "General"
    return chunks


def unload() -> None:  # parity with the reference API
    return None
