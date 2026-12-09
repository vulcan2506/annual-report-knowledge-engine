"""PyMuPDF ingestion with the reference pipeline's markdown -> JSONL shape.

The important idea replicated here is deliberately simple:

1. Every page is converted to markdown. Headings become ``##`` lines, prose is
   kept as text, and every detected table becomes a pipe-delimited markdown
   table with a real header row and a ``|---|---|`` separator.
2. The markdown is walked structurally. A table is one chunk; prose is packed
   into text chunks. Each chunk carries its section header and source pages.
3. Before a table chunk is stored, its markdown is converted to JSONL: the
   header row becomes object keys and every data row becomes one JSON object.
   That is what preserves the line-item -> year -> value relationship.

PyMuPDF is the only extractor. No PDF bytes are ever sent to an LLM here, and
no Docling/TableFormer dependency is required.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from core.extract import extract_document

log = logging.getLogger(__name__)

# ── Text cleanup ───────────────────────────────────────────────────────────────


def _clean_text(text: str) -> str:
    text = str(text or "").replace("<br>", "\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    return text.strip()


def _cell(value: Any) -> str:
    text = _clean_text(value)
    # A literal pipe inside a cell would break the markdown grid.
    return text.replace("|", "/").replace("\n", " ").strip()


# ── Markdown rendering ────────────────────────────────────────────────────────


def _merged_header(header: list[list[str]], width: int) -> list[str]:
    """Collapse a multi-row table header into one header row.

    PyMuPDF may return two header lines (e.g. ``Particulars | Note | 2024 |
    2023`` and a second line for sub-labels). For JSONL we need exactly one key
    per column, so repeated/empty fragments are joined per column.
    """
    merged: list[str] = []
    for col in range(width):
        parts: list[str] = []
        for row in header:
            if col < len(row):
                value = _cell(row[col])
                if value and value not in parts:
                    parts.append(value)
        merged.append(" ".join(parts))
    return merged


def table_to_markdown(header: list[list[str]], rows: list[list[str]]) -> list[str]:
    """Render a detected table as pipe-delimited markdown."""
    width = 0
    if header:
        width = max(len(row) for row in header)
    if rows:
        width = max(width, max(len(row) for row in rows))
    if width == 0:
        return []

    merged = _merged_header(header, width)
    if not any(merged):
        merged = [f"Column_{i + 1}" for i in range(width)]
    else:
        for i, value in enumerate(merged):
            if not value:
                merged[i] = f"Column_{i + 1}"
        # The first column of a financial table is its row label.
        if merged[0].startswith("Column_") and rows:
            merged[0] = "Particulars"

    lines = [
        "| " + " | ".join(merged) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in rows:
        cells = [_cell(cell) for cell in row[:width]]
        cells.extend([""] * (width - len(cells)))
        if any(cells):
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def _page_markdown(page_no: int, elements: Iterable[dict[str, Any]]) -> str:
    lines: list[str] = []
    for element in elements:
        if element.get("page") != page_no:
            continue
        kind = element.get("kind")
        if kind == "heading":
            heading = " ".join(str(element.get("text", "")).split())
            if heading:
                lines.append(f"## {heading}")
        elif kind == "table":
            lines.extend(
                table_to_markdown(
                    element.get("header", []), element.get("rows", [])
                )
            )
        else:
            text = str(element.get("text", "")).strip()
            if text:
                lines.append(text)
    return "\n".join(lines).strip()


def extract_pdf_to_markdown(pdf_path: str | Path) -> list[dict[str, str]]:
    """Return one markdown document per PDF page.

    The list index (0-based) is the PDF page index, matching the reference
    pipeline's ``md_pages[i]`` invariant. Chunking later uses ``i + 1`` as the
    human page number.
    """
    elements, page_count = extract_document(str(pdf_path))
    pages: list[dict[str, str]] = []
    for index in range(page_count):
        pages.append({"text": _page_markdown(index + 1, elements)})
    return pages


# ── Markdown table -> JSONL ───────────────────────────────────────────────────


def _is_garbled_header(raw_headers: list[str]) -> bool:
    """Detect a data row that was mistaken for a header row.

    Unlike lab reports, annual-report headers legitimately contain years
    (``2024`` / ``2023``) and note numbers. Only reject headers that are
    clearly numeric data, not column names.
    """
    for header in raw_headers:
        value = header.strip()
        if not value:
            continue
        if re.search(r"\b20\d{2}\b", value):
            continue
        if re.fullmatch(r"[\(\-\u2013\u2014]?\s*[\d,]+(?:\.\d+)?\s*\)?%?", value):
            return True
        if re.search(r"\d+\.\d+", value) and len(value) < 24:
            return True
        if re.search(r"\d", value) and not re.search(r"[A-Za-z]{3,}", value):
            return True
    return False


def md_table_to_jsonl(table_lines: list[str]) -> str:
    """Convert one or more pipe-delimited markdown tables to JSONL.

    Each data row becomes a JSON object whose keys are the table's header
    cells. This is the same contract as the reference ``_md_table_to_jsonl``.
    """
    if len(table_lines) < 3:
        return "\n".join(table_lines)

    all_rows: list[str] = []
    separators = [
        i
        for i, line in enumerate(table_lines)
        if re.match(r"^\|[\s\-:|]+\|$", line.strip())
    ]
    if not separators:
        separators = [1]

    for sep_no, sep_idx in enumerate(separators):
        header_idx = sep_idx - 1
        if header_idx < 0:
            continue
        end_idx = (
            separators[sep_no + 1] - 1
            if sep_no + 1 < len(separators)
            else len(table_lines)
        )

        raw_headers = [
            h.strip() for h in table_lines[header_idx].strip().strip("|").split("|")
        ]

        if _is_garbled_header(raw_headers):
            headers = [f"Column_{i + 1}" for i in range(len(raw_headers))]
            data_lines = [table_lines[header_idx]] + table_lines[sep_idx + 1 : end_idx]
        else:
            headers = []
            seen: dict[str, int] = {}
            for col_no, raw in enumerate(raw_headers, start=1):
                value = _clean_text(raw) or f"Column_{col_no}"
                if value in seen:
                    seen[value] += 1
                    value = f"{value}_{seen[value]}"
                else:
                    seen[value] = 0
                headers.append(value)
            data_lines = table_lines[sep_idx + 1 : end_idx]

        for line in data_lines:
            if not line.strip():
                continue
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            while len(cols) > len(headers):
                headers.append(f"Column_{len(headers) + 1}")
            row = {
                headers[i]: _clean_text(cols[i]) if i < len(cols) else ""
                for i in range(len(headers))
            }
            if any(row.values()):
                all_rows.append(json.dumps(row, ensure_ascii=False))

    return "\n".join(all_rows)


# ── Structural chunking ──────────────────────────────────────────────────────

_TAB_DATA_RE = re.compile(
    r"(?:%|₹|rs\.?|inr|crore|lakh|million|billion|per share|eps)",
    re.IGNORECASE,
)


def _is_tab_data_row(line: str) -> bool:
    """Detect tab-separated data rows (kept for parity with the reference)."""
    stripped = line.strip()
    if not stripped or stripped.startswith("|"):
        return False
    parts = stripped.split("\t")
    if len(parts) < 2:
        return False
    return any(re.search(r"\d+\.?\d*", p) for p in parts) or bool(
        _TAB_DATA_RE.search(stripped)
    )


def _tab_rows_to_jsonl(header: str, data_lines: list[str]) -> str:
    if not data_lines:
        return ""
    max_cols = max(len(line.strip().split("\t")) for line in data_lines)
    if max_cols >= 4:
        headers = ["Item", "Value", "Unit", "Reference"]
    elif max_cols == 3:
        headers = ["Item", "Value", "Unit"]
    elif max_cols == 2:
        headers = ["Item", "Value"]
    else:
        headers = [f"Column_{i + 1}" for i in range(max_cols)]

    rows = []
    for line in data_lines:
        fields = [field.strip() for field in line.strip().split("\t")]
        fields.extend([""] * (len(headers) - len(fields)))
        row = {headers[i]: _clean_text(fields[i]) for i in range(len(headers))}
        if any(row.values()):
            rows.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(rows)


def _detect_section_break(line: str) -> Optional[str]:
    text = line.strip()
    if not (5 < len(text) < 200):
        return None
    if text.startswith(("- ", "* ", "+ ")) or re.match(r"^\d+[.)]\s", text):
        return None
    if text.isupper():
        alpha = sum(1 for char in text if char.isalpha())
        if not re.search(r"\d{2,}", text) or alpha / max(len(text), 1) > 0.6:
            return text
    if (text.startswith("**") and text.endswith("**")) or (
        text.startswith("__") and text.endswith("__")
    ):
        return text.strip("*_").strip()
    return None


def chunk_by_structure(md_pages: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Walk markdown pages and emit atomic table / packed text chunks."""
    chunks: list[dict[str, Any]] = []
    current_header = "Introduction / Front Matter"
    current_text: list[str] = []
    current_table: list[str] = []
    in_table = False
    current_pages: set[int] = set()

    in_tab_data = False
    tab_data_lines: list[str] = []
    tab_header = ""
    tab_pages: set[int] = set()
    tab_pending_section: Optional[str] = None

    def flush_text() -> None:
        body = _clean_text("\n".join(current_text))
        if body and not re.match(r"^#+\s*$", body):
            chunks.append(
                {
                    "section_header": current_header,
                    "text": body,
                    "pages": sorted(current_pages),
                }
            )
        current_text.clear()
        current_pages.clear()

    def flush_table() -> None:
        if current_table:
            body = md_table_to_jsonl(current_table)
            if body.strip():
                chunks.append(
                    {
                        "section_header": current_header + " (Table)",
                        "text": body,
                        "_temp_raw_md": "\n".join(current_table),
                        "pages": sorted(current_pages),
                    }
                )
        current_table.clear()
        current_pages.clear()

    def flush_tab_data() -> None:
        nonlocal in_tab_data, tab_data_lines, tab_header, tab_pages
        if tab_data_lines:
            body = _tab_rows_to_jsonl(tab_header, tab_data_lines)
            if body.strip():
                suffix = "" if tab_header.endswith("(Table)") else " (Table)"
                chunks.append(
                    {
                        "section_header": tab_header + suffix,
                        "text": body,
                        "pages": sorted(tab_pages),
                    }
                )
        tab_data_lines = []
        tab_pages = set()
        in_tab_data = False

    for page_no, page in enumerate(md_pages, start=1):
        for line in page.get("text", "").splitlines():
            stripped = line.strip()
            is_pipe_table = stripped.startswith("|") and stripped.endswith("|")
            is_tab_row = _is_tab_data_row(line)
            heading_match = re.match(r"^(#{1,6})\s+(.*)", stripped)
            section_break = _detect_section_break(line)

            if is_pipe_table:
                if in_tab_data:
                    flush_tab_data()
                if not in_table:
                    flush_text()
                    in_table = True
                current_table.append(line)
                current_pages.add(page_no)
                continue

            if in_table:
                flush_table()
                in_table = False

            if heading_match:
                if in_tab_data:
                    flush_tab_data()
                flush_text()
                current_header = heading_match.group(2).strip()
                current_pages.add(page_no)
                tab_pending_section = None
                continue

            if is_tab_row:
                if in_tab_data and tab_pending_section:
                    flush_tab_data()
                    in_tab_data = True
                    tab_header = tab_pending_section
                    tab_data_lines = [line]
                    tab_pages = {page_no}
                    tab_pending_section = None
                elif in_tab_data:
                    tab_data_lines.append(line)
                    tab_pages.add(page_no)
                else:
                    header = tab_pending_section or current_header
                    in_tab_data = True
                    tab_header = header
                    tab_data_lines = [line]
                    tab_pages = {page_no}
                    tab_pending_section = None
                continue

            if section_break:
                if in_tab_data:
                    tab_pending_section = section_break
                    tab_pages.add(page_no)
                else:
                    flush_text()
                    current_header = section_break
                    current_pages.add(page_no)
                current_header = section_break
                continue

            if in_tab_data:
                flush_tab_data()
            current_text.append(line)
            current_pages.add(page_no)
            tab_pending_section = None

    if in_tab_data:
        flush_tab_data()
    flush_text()
    flush_table()
    return chunks


# ── Chunk assembly ───────────────────────────────────────────────────────────


def _page_span(pages: list[int]) -> tuple[int, int, str]:
    if not pages:
        return 0, 0, "?"
    start, end = pages[0], pages[-1]
    return start, end, str(start) if start == end else f"{start}-{end}"


def _detect_scope(section_header: str, previous: str = "") -> str:
    lowered = section_header.lower()
    has_standalone = "standalone" in lowered
    has_consolidated = "consolidated" in lowered
    if has_standalone and not has_consolidated:
        return "Standalone"
    if has_consolidated and not has_standalone:
        return "Consolidated"
    return previous


def _table_rows(text: str) -> tuple[list[str], list[list[str]]]:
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
    if not rows:
        return [], []
    header: list[str] = []
    for row in rows:
        for key in row:
            if key not in header:
                header.append(key)
    matrix = [[str(row.get(key, "")) for key in header] for row in rows]
    return header, matrix


def _is_jsonl_table(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(
        line.startswith("{") and line.endswith("}") for line in lines[:3]
    )


def process_single_pdf(
    pdf_path: str | Path,
    output_dir: str | Path,
    *,
    source_doc: Optional[str] = None,
    global_id: Optional[dict[str, int]] = None,
) -> list[dict[str, Any]]:
    """Extract one PDF and return chunks in the reference Stage 1 schema."""
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    temp_md_dir = output_dir / "temp_md"
    temp_md_dir.mkdir(parents=True, exist_ok=True)

    if global_id is None:
        global_id = {"id": 0}

    md_pages = extract_pdf_to_markdown(pdf_path)
    raw_chunks = chunk_by_structure(md_pages)

    # Same noise gate as the reference: drop table-of-contents/index pages and
    # fragments that contain almost no words.
    valid: list[dict[str, Any]] = []
    for chunk in raw_chunks:
        header = chunk["section_header"].lower()
        if any(token in header for token in ("table of contents", "contents", "index")):
            continue
        if len(chunk["text"].split()) <= 5:
            continue
        valid.append(chunk)

    chunks: list[dict[str, Any]] = []
    previous_scope = ""
    for chunk in valid:
        chunk_id = global_id["id"]
        pages = chunk.get("pages", [])
        page_start, page_end, page_range = _page_span(pages)
        section_header = _clean_text(chunk["section_header"])
        scope = _detect_scope(section_header, previous_scope)
        previous_scope = scope

        text = chunk["text"]
        is_table = _is_jsonl_table(text)
        header, rows = _table_rows(text) if is_table else ([], [])

        md_file_path = None
        if "_temp_raw_md" in chunk:
            md_path = temp_md_dir / f"table_{chunk_id}.md"
            md_path.write_text(chunk["_temp_raw_md"], encoding="utf-8")
            try:
                md_file_path = str(md_path.relative_to(output_dir))
            except ValueError:
                md_file_path = str(md_path)

        chunks.append(
            {
                # Reference schema
                "chunk_id": chunk_id,
                "section_header": section_header,
                "text": text,
                "md_file_path": md_file_path,
                "keywords": [],
                "source_doc": source_doc or pdf_path.name,
                "page_range": page_range,
                "master_label": None,
                "description": None,
                "_rectified": False,
                # Compatibility schema used by the answer engine / old tests
                "id": f"{pdf_path.stem}_c{chunk_id:05d}",
                "type": "table" if is_table else "text",
                "section": re.sub(
                    r"\s*\(Table\)\s*$", "", section_header, flags=re.IGNORECASE
                ).strip(),
                "subsection": "",
                "scope": scope,
                "page_start": page_start,
                "page_end": page_end,
                "header": header,
                "rows": rows,
            }
        )
        global_id["id"] += 1

    return chunks
