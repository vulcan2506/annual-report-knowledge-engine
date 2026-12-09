"""Post-ingestion table rectification pass.

This is the deterministic half of the reference ``rectifier.py``: parse JSONL,
strip markdown artifacts, drop empty columns/rows, and re-serialize. The
reference pipeline can additionally call an LLM to repair badly mangled
tables; this project deliberately keeps extraction local and deterministic, so
no PDF/table content leaves the machine here.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

log = logging.getLogger(__name__)


def _is_table_chunk(chunk: dict[str, Any]) -> bool:
    lines = [line.strip() for line in chunk.get("text", "").splitlines() if line.strip()]
    return bool(lines) and all(
        line.startswith("{") and line.endswith("}") for line in lines[:3]
    )


def _parse_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _rows_to_text(rows: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)


def _strip_markup(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        new_row: dict[str, Any] = {}
        for key, value in row.items():
            clean_key = re.sub(r"\*\*([^*]+)\*\*", r"\1", str(key))
            clean_key = re.sub(r"__([^_]+)__", r"\1", clean_key).strip()
            clean_value = re.sub(r"\*\*([^*]+)\*\*", r"\1", str(value or ""))
            clean_value = re.sub(r"__([^_]+)__", r"\1", clean_value)
            clean_value = re.sub(r"[\n\r\t]+", " ", clean_value)
            clean_value = re.sub(r"\s{2,}", " ", clean_value).strip()
            new_row[clean_key or f"Column_{len(new_row) + 1}"] = clean_value
        cleaned.append(new_row)
    return cleaned


def _drop_empty_cols(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    if not rows:
        return rows, []
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    keep = [
        col
        for col in columns
        if any(str(row.get(col, "")).strip() for row in rows)
    ]
    out = [{col: row.get(col, "") for col in keep} for row in rows]
    return out, keep


def _drop_repeated_headers(
    rows: list[dict[str, Any]], columns: list[str]
) -> list[dict[str, Any]]:
    """Remove a header row that leaked into the body after a page break."""
    if len(rows) <= 1:
        return rows
    normalized = [" ".join(str(col).lower().split()) for col in columns]
    kept = []
    for row in rows:
        values = [" ".join(str(row.get(col, "")).lower().split()) for col in columns]
        if values == normalized:
            continue
        if sum(1 for value in values if value) <= 1 and values[0] in ("particulars", ""):
            continue
        kept.append(row)
    return kept


def _rectify_table_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    rows = _parse_rows(chunk.get("text", ""))
    if not rows:
        return chunk

    rows = _strip_markup(rows)
    rows, columns = _drop_empty_cols(rows)
    rows = _drop_repeated_headers(rows, columns)
    rows = [row for row in rows if any(str(value).strip() for value in row.values())]

    if not rows:
        chunk = {**chunk, "_rectified": True}
        chunk["text"] = ""
        chunk["header"] = []
        chunk["rows"] = []
        return chunk

    # Rebuild the matrix from the union of keys so every JSONL row shares the
    # same key set, exactly like the reference registry/index expects.
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    matrix = [[str(row.get(key, "")) for key in columns] for row in rows]

    return {
        **chunk,
        "text": _rows_to_text(rows),
        "header": columns,
        "rows": matrix,
        "_rectified": True,
    }


def rectify(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for chunk in chunks:
        if _is_table_chunk(chunk):
            chunk = _rectify_table_chunk(chunk)
            if not chunk.get("text"):
                continue
        else:
            chunk = {**chunk, "_rectified": True}
        out.append(chunk)
    return out


def unload() -> None:  # parity with the reference API
    return None
