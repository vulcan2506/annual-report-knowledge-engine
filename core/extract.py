"""PyMuPDF-only document extraction.

Design goals
------------
1. Never hand a raw PDF to an LLM. Everything below is local, deterministic
   geometry work on `pymupdf` primitives.
2. Preserve financial-table structure. Annual-report statements are usually
   *borderless*, so `page.find_tables(strategy="lines")` returns nothing and
   `strategy="text"` scrambles columns. We instead rebuild the grid from word
   bounding boxes:
      words -> rows (y-clustering) -> column bands (x-projection) -> cells
3. Keep enough metadata (page, section header, table rows) for strict
   page + excerpt citations downstream.
"""

from __future__ import annotations

import re
import statistics
from typing import Any

try:  # PyMuPDF >= 1.24 exposes the modern name
    import pymupdf
except ImportError:  # pragma: no cover - legacy fallback
    import fitz as pymupdf  # type: ignore

# A standalone financial token: 1,234 / (1,234.5) / 12.3% / -45 / 2024
_NUM_RE = re.compile(r"^[\(\-\u2013\u2014]?\s*[\d,]+(?:\.\d+)?\s*\)?%?$")

# Headings that are worth treating as section anchors even if styling is flat.
_SECTION_HINTS = (
    "statement of profit and loss",
    "statement of financial position",
    "balance sheet",
    "cash flow statement",
    "statement of cash flows",
    "notes to the",
    "notes forming part",
    "management discussion",
    "directors' report",
    "auditor",
    "segment",
    "revenue from operations",
    "key financial",
)


def _is_number(token: str) -> bool:
    token = token.strip()
    if not token or not any(ch.isdigit() for ch in token):
        return False
    return bool(_NUM_RE.match(token))


def _cluster_rows(words: list, tol: float = 3.0) -> list[dict[str, Any]]:
    """Group words into visual rows by vertical centre."""
    rows: list[dict[str, Any]] = []
    for word in sorted(words, key=lambda w: (w[1] + w[3]) / 2):
        yc = (word[1] + word[3]) / 2
        for row in rows:
            if abs(row["y"] - yc) <= tol:
                row["words"].append(word)
                row["y"] = (row["y"] * row["n"] + yc) / (row["n"] + 1)
                row["n"] += 1
                break
        else:
            rows.append({"y": yc, "n": 1, "words": [word]})
    rows.sort(key=lambda r: r["y"])
    for row in rows:
        row["words"].sort(key=lambda w: w[0])
    return rows


def _column_bands(words: list, min_gap: float = 5.0) -> list[tuple[float, float]]:
    """Find vertical whitespace corridors; each corridor separates two columns.

    We project every word's x-interval onto a 1pt coverage strip. A run of
    uncovered x values wider than `min_gap` is a real column boundary, which
    works for both left-aligned labels and right-aligned numbers.
    """
    if not words:
        return []
    x_min = min(w[0] for w in words)
    x_max = max(w[2] for w in words)
    width = max(1, int(x_max - x_min) + 1)
    coverage = [0] * width
    for w in words:
        lo = max(0, int(w[0] - x_min))
        hi = min(width - 1, int(w[2] - x_min))
        for x in range(lo, hi + 1):
            coverage[x] += 1

    gaps: list[tuple[float, float]] = []
    start: int | None = None
    for i, value in enumerate(coverage):
        if value == 0:
            if start is None:
                start = i
        elif start is not None:
            if i - start >= min_gap:
                gaps.append((x_min + start, x_min + i))
            start = None
    if start is not None and width - start >= min_gap:
        gaps.append((x_min + start, x_min + width))

    bounds = [x_min]
    for gap_start, _gap_end in gaps:
        if gap_start > bounds[-1] + 1:
            bounds.append(gap_start)
    bounds.append(x_max + 0.1)
    if len(bounds) < 3:  # a single column is not a table
        return []
    return list(zip(bounds[:-1], bounds[1:]))


def _best_column(word: tuple, bands: list[tuple[float, float]]) -> int:
    """Assign a word to the column band it overlaps most."""
    best_idx, best_overlap = 0, float("-inf")
    for idx, (c0, c1) in enumerate(bands):
        overlap = min(word[2], c1) - max(word[0], c0)
        if overlap > best_overlap:
            best_idx, best_overlap = idx, overlap
    return best_idx


def _detect_tables(words: list) -> list[dict[str, Any]]:
    """Return table regions found via row/column geometry."""
    if not words:
        return []

    rows = _cluster_rows(words)
    numeric_flags = []
    for row in rows:
        tokens = [w[4] for w in row["words"]]
        if not tokens:
            numeric_flags.append(False)
            continue
        numeric = sum(1 for t in tokens if _is_number(t))
        numeric_flags.append(len(tokens) >= 2 and numeric / len(tokens) >= 0.30)

    # Consecutive numeric-heavy rows form a candidate table.
    groups: list[list[dict]] = []
    i = 0
    while i < len(rows):
        if not numeric_flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(rows) and numeric_flags[j + 1]:
            j += 1
        groups.append(rows[i : j + 1])
        i = j + 1

    tables: list[dict[str, Any]] = []
    for group in groups:
        group_words = [w for row in group for w in row["words"]]
        total = len(group_words)
        numbers = sum(1 for w in group_words if _is_number(w[4]))
        if len(group) < 2 or total < 6 or numbers < 3 or numbers / total < 0.25:
            continue

        bands = _column_bands(group_words)
        if not bands:
            continue

        grid: list[list[str]] = []
        for row in group:
            cells = [""] * len(bands)
            for word in row["words"]:
                idx = _best_column(word, bands)
                cells[idx] = (cells[idx] + " " + word[4]).strip()
            if any(cells):
                grid.append(cells)

        # Leading rows without a text line-item are headers: a bare year row
        # ("2024 | 2023") must stay attached so citations show the right column.
        header: list[list[str]] = []
        hi = 0
        while hi < len(grid) and hi < 3:
            cells = [c for c in grid[hi] if c.strip()]
            has_label = any(re.search(r"[A-Za-z]{3,}", c) for c in cells)
            numeric_cells = sum(1 for c in cells if _is_number(c))
            joined = " ".join(cells).lower()
            header_words = any(
                word in joined
                for word in ("particulars", "year ended", "march 31", "description")
            )
            if header_words and numeric_cells >= 2:
                header.append(grid[hi])
                hi += 1
                continue
            if has_label and numeric_cells > 1:
                break
            if numeric_cells <= 1 or not has_label:
                header.append(grid[hi])
                hi += 1
                continue
            break
        body = grid[hi:]
        if not body:
            continue

        bbox = (
            min(w[0] for w in group_words),
            min(w[1] for w in group_words),
            max(w[2] for w in group_words),
            max(w[3] for w in group_words),
        )
        tables.append({"header": header, "rows": body, "bbox": bbox})
    return tables


def _overlap_ratio(bbox_a, bbox_b) -> float:
    ax0, ay0, ax1, ay1 = bbox_a
    bx0, by0, bx1, by1 = bbox_b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    area = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    return inter / area


def _looks_like_heading(text: str, max_size: float, bold: bool, body_size: float) -> bool:
    compact = " ".join(text.split())
    if not compact or len(compact) > 95:
        return False
    lowered = compact.lower()
    # Table column headers masquerade as headings ("Particulars Note Year ended...").
    if lowered.startswith("particulars"):
        return False
    # Pure numbers / year pairs ("2024 2023") are not section headers.
    if not re.search(r"[A-Za-z]{3,}", compact):
        return False
    if any(hint in lowered for hint in _SECTION_HINTS):
        return True
    if len(compact.split()) > 14:
        return False
    return bold or max_size >= body_size * 1.18


def _has_year_row(header: list[list[str]]) -> bool:
    return any(re.search(r"20\d{2}", " ".join(row)) for row in header)


def _propagate_headers(tables: list[dict[str, Any]]) -> None:
    """Give split table fragments the page's year header.

    A balance sheet or P&L is often broken into sub-sections by headings, so
    only the first fragment physically contains the "2024 | 2023" row. Copying
    it to same-width siblings keeps every cited row's year columns meaningful.
    """
    reference = next(
        (t["header"] for t in tables if t["header"] and _has_year_row(t["header"])),
        None,
    )
    if not reference:
        return
    width = len(reference[0])
    for table in tables:
        if table["header"] and _has_year_row(table["header"]):
            continue
        if table["rows"] and len(table["rows"][0]) == width:
            table["header"] = reference


def _page_elements(page, page_no: int) -> list[dict[str, Any]]:
    """Extract headings, paragraphs and tables for one page in reading order."""
    data = page.get_text("dict")
    words = page.get_text("words")

    sizes = []
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span["text"].strip():
                    sizes.append(span["size"])
    body_size = statistics.median(sizes) if sizes else 10.0

    tables = _detect_tables(words)
    table_boxes = [t["bbox"] for t in tables]

    elements: list[dict[str, Any]] = []

    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        bbox = block["bbox"]
        if any(_overlap_ratio(bbox, tb) > 0.30 for tb in table_boxes):
            continue

        lines = []
        max_size = 0.0
        bold = False
        for line in block.get("lines", []):
            line_text = " ".join(
                s["text"].strip() for s in line.get("spans", []) if s["text"].strip()
            )
            if not line_text:
                continue
            lines.append(line_text)
            for span in line.get("spans", []):
                max_size = max(max_size, span["size"])
                if "bold" in span.get("font", "").lower() or (span.get("flags", 0) & 16):
                    bold = True

        text = "\n".join(lines).strip()
        if not text:
            continue
        kind = "heading" if _looks_like_heading(text, max_size, bold, body_size) else "text"
        elements.append({"kind": kind, "text": text, "bbox": bbox, "page": page_no})

    for table in tables:
        # Borderless statements put the year row in a text line above the grid
        # (e.g. "2024\n2023"). Recover it so split fragments keep year context.
        if not table["header"]:
            above = [
                el
                for el in elements
                if el["kind"] in ("text", "heading")
                and el["bbox"][1] < table["bbox"][1]
                and len(dict.fromkeys(re.findall(r"\b(20\d{2})\b", el["text"]))) >= 2
            ]
            if above:
                label = max(above, key=lambda el: el["bbox"][1])
                years = list(dict.fromkeys(re.findall(r"\b(20\d{2})\b", label["text"])))
                width = len(table["rows"][0])
                if len(years) >= 2 and width >= 2:
                    take = years[-width:]
                    row = [""] * width
                    for offset, year in enumerate(take):
                        row[width - len(take) + offset] = year
                    table["header"] = [row]

    _propagate_headers(tables)

    for table in tables:
        elements.append(
            {
                "kind": "table",
                "header": table["header"],
                "rows": table["rows"],
                "bbox": table["bbox"],
                "page": page_no,
            }
        )

    elements.sort(key=lambda e: (round(e["bbox"][1], 1), round(e["bbox"][0], 1)))
    return elements


def extract_document(pdf_path: str) -> tuple[list[dict[str, Any]], int]:
    """Return (reading-order elements, page count) for a PDF."""
    doc = pymupdf.open(pdf_path)
    try:
        elements: list[dict[str, Any]] = []
        for index, page in enumerate(doc):
            elements.extend(_page_elements(page, index + 1))
        return elements, doc.page_count
    finally:
        doc.close()
