"""Deterministic chunk enrichment.

Mirrors the reference Stage 1 stage that adds ``keywords``, ``description``,
``text_quality_score`` and ``_quality_status``. The reference uses KeyBERT +
an LLM for some of this; here the same fields are produced locally so the
pipeline has no model-download or API dependency at index time.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

_STOP = {
    "the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are",
    "was", "were", "as", "at", "by", "with", "from", "that", "this", "it", "its",
    "be", "been", "being", "we", "our", "their", "there", "these", "those",
    "has", "have", "had", "will", "would", "could", "should", "may", "might",
    "not", "no", "than", "then", "also", "into", "over", "under", "which",
    "who", "whom", "whose", "what", "when", "where", "how", "all", "any",
    "each", "other", "such", "only", "same", "so", "up", "out", "if", "but",
    "per", "during", "within", "without", "upon", "including", "include",
    "included", "amount", "amounts", "year", "years", "ended", "march",
    "particulars", "note", "notes", "rs", "inr", "total",
}

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z&'-]{2,}")
_NUM_RE = re.compile(r"\d")


def _table_values(text: str) -> list[str]:
    values: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            values.extend(str(value) for value in row.values() if str(value).strip())
    return values


def extract_keywords(text: str, limit: int = 8) -> list[str]:
    source = " ".join(_table_values(text)) if text.lstrip().startswith("{") else text
    tokens = [token.lower() for token in _TOKEN_RE.findall(source)]
    tokens = [token for token in tokens if token not in _STOP and len(token) > 2]
    counts = Counter(tokens)

    # Add a few bigrams; financial phrases ("revenue from operations") matter
    # more than isolated tokens.
    words = tokens
    for left, right in zip(words, words[1:]):
        if left not in _STOP and right not in _STOP:
            counts[f"{left} {right}"] += 0.8

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    out: list[str] = []
    for phrase, _score in ranked:
        if phrase not in out:
            out.append(phrase)
        if len(out) >= limit:
            break
    return out


def _first_sentences(text: str, max_chars: int = 260) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if not compact:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", compact)
    picked = sentences[0]
    if len(picked) < 80 and len(sentences) > 1:
        picked = f"{picked} {sentences[1]}"
    return picked[:max_chars].strip()


def build_description(chunk: dict[str, Any]) -> str:
    text = chunk.get("text", "")
    section = chunk.get("section_header", "")

    if chunk.get("type") == "table":
        header = chunk.get("header") or []
        rows = chunk.get("rows") or []
        cols = ", ".join(str(col) for col in header[:6]) or "unnamed columns"
        first = ""
        if rows:
            first_cells = [str(cell) for cell in rows[0] if str(cell).strip()]
            first = " First row: " + " / ".join(first_cells[:4]) + "."
        return (
            f"Table under '{section}' with {len(rows)} row(s) and columns: {cols}."
            f"{first}"
        )[:360]

    summary = _first_sentences(text)
    if section:
        return f"{section}: {summary}"[:360]
    return summary[:360]


def quality_score(chunk: dict[str, Any]) -> float:
    text = chunk.get("text", "")
    if not text.strip():
        return 0.0

    if chunk.get("type") == "table":
        rows = chunk.get("rows") or []
        header = chunk.get("header") or []
        if not rows or not header:
            return 0.30
        filled = sum(
            1 for row in rows for cell in row if str(cell).strip()
        )
        cells = max(1, len(rows) * len(header))
        density = filled / cells
        score = 0.68 + 0.22 * density
        if len(header) >= 2 and len(rows) >= 2:
            score += 0.05
        return round(min(0.99, score), 3)

    words = text.split()
    if len(words) < 8:
        return 0.35
    alpha = sum(1 for char in text if char.isalnum()) / max(1, len(text))
    numbers = len(_NUM_RE.findall(text))
    length = min(1.0, len(words) / 90.0)
    score = 0.45 + 0.35 * length + 0.15 * min(1.0, alpha * 1.4)
    if numbers:
        score += 0.02
    if len(words) < 15:
        score -= 0.12
    return round(max(0.05, min(0.99, score)), 3)


def status_for(score: float) -> str:
    if score >= 0.85:
        return "EXCELLENT"
    if score >= 0.70:
        return "ADEQUATE"
    if score >= 0.45:
        return "WEAK"
    return "POOR"


def enrich_chunks(
    chunks: list[dict[str, Any]],
    *,
    use_keybert: bool = True,
    keybert_limit: int | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [dict(chunk) for chunk in chunks]

    # KeyBERT path (showcase). Only chunks that still need keywords are sent;
    # if the package/model is missing, the lexical fallback below fills them.
    if use_keybert:
        try:
            from . import keywords as keybert_module

            if keybert_module.is_available():
                candidates = [
                    index
                    for index, chunk in enumerate(out)
                    if not chunk.get("keywords")
                    and len(str(chunk.get("text", "")).split()) >= 12
                ]
                if keybert_limit is not None:
                    candidates = candidates[:keybert_limit]
                if candidates:
                    results = keybert_module.extract_keywords_batch(
                        [out[index].get("text", "") for index in candidates]
                    )
                    for index, result in zip(candidates, results):
                        if result:
                            out[index]["keywords"] = result
                            out[index]["enrichment_source"] = "keybert"
        except Exception:
            pass

    for chunk in out:
        if not chunk.get("keywords"):
            chunk["keywords"] = extract_keywords(chunk.get("text", ""))
            chunk["enrichment_source"] = "internal"
        if not chunk.get("description"):
            chunk["description"] = build_description(chunk)
        score = quality_score(chunk)
        chunk["text_quality_score"] = score
        chunk["_quality_status"] = status_for(score)
        chunk.setdefault("enrichment_source", "internal")
        chunk.setdefault("qna", [])
    return out


def unload() -> None:  # parity with the reference API
    return None
