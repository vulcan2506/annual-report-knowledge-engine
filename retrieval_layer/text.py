"""Shared tokenization, financial query expansion and excerpt helpers."""

from __future__ import annotations

import json
import re
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_YEAR_RE = re.compile(r"(?:fy\s*)?(20\d{2})(?:\s*[-/]\s*(\d{2}))?", re.I)

STOPWORDS = {
    "the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are",
    "was", "were", "what", "which", "how", "much", "many", "did", "does", "do",
    "as", "at", "by", "with", "from", "that", "this", "it", "its", "be", "been",
    "please", "tell", "me", "about", "according", "report", "annual", "give",
    "show", "state", "mentioned", "provide", "value", "figure", "figures",
}

SYNONYMS = {
    "revenue": ["revenue", "income", "turnover", "sales"],
    "sales": ["sales", "revenue", "turnover"],
    "profit": ["profit", "pat", "earnings", "income"],
    "pat": ["pat", "profit", "profit after tax"],
    "ebitda": ["ebitda", "operating profit"],
    "expenses": ["expense", "expenses", "cost", "costs"],
    "assets": ["asset", "assets"],
    "liabilities": ["liability", "liabilities"],
    "equity": ["equity", "shareholder", "net worth"],
    "dividend": ["dividend", "payout"],
    "cash": ["cash", "liquid"],
    "borrowings": ["borrowing", "borrowings", "debt", "loan"],
    "employees": ["employee", "employees", "headcount", "staff"],
    "auditor": ["auditor", "audit", "auditors"],
    "segment": ["segment", "segments", "business"],
}

FIN_PHRASES = (
    "revenue from operations",
    "total income",
    "other income",
    "total expenses",
    "employee benefit expenses",
    "profit before tax",
    "profit for the year",
    "profit after tax",
    "earnings per share",
    "basic earnings per share",
    "diluted earnings per share",
    "total assets",
    "total equity",
    "total liabilities",
    "total current assets",
    "total non-current assets",
    "total current liabilities",
    "total non-current liabilities",
    "cash and cash equivalents",
    "dividend per share",
    "cost of sales",
    "gross profit",
    "operating profit",
    "net profit",
    "finance cost",
    "depreciation and amortisation",
    "trade receivables",
    "trade payables",
    "retained earnings",
)

STATEMENT_HINTS = (
    "statement of profit and loss",
    "statement of financial position",
    "balance sheet",
    "cash flow statement",
    "statement of cash flows",
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS]


def expand_query(query: str) -> tuple[list[str], set[str]]:
    tokens = content_tokens(query)
    expanded = list(tokens)
    for token in tokens:
        expanded.extend(SYNONYMS.get(token, []))

    years: set[str] = set()
    for match in _YEAR_RE.finditer(query):
        full, short = match.group(1), match.group(2)
        years.add(full)
        if short:
            years.add(f"{full[:2]}{short}")
        years.add(f"fy{full}")
        if short:
            years.add(f"fy{short}")
            years.add(f"{full[:2]}-{short}")
    for token in tokens:
        if token.startswith("fy") and len(token) >= 6 and token[2:].isdigit():
            digits = token[2:]
            years.add(digits if len(digits) == 4 else f"20{digits}")
    return expanded, years


def parse_jsonl_rows(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def is_jsonl_table(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(
        line.startswith("{") and line.endswith("}") for line in lines[:3]
    )


def chunk_row_text(chunk: dict[str, Any]) -> str:
    text = str(chunk.get("text", ""))
    if is_jsonl_table(text):
        return " ".join(
            " ".join(str(value) for value in row.values())
            for row in parse_jsonl_rows(text)
        ).lower()
    rows = chunk.get("rows") or []
    return " ".join(" ".join(str(cell) for cell in row) for row in rows).lower()


def make_excerpt(chunk: dict[str, Any], query: str, max_chars: int = 700) -> str:
    """Return a verbatim, query-focused excerpt from a chunk."""
    text = str(chunk.get("text", ""))
    if not text.strip():
        return ""

    if is_jsonl_table(text):
        rows = parse_jsonl_rows(text)
        header = chunk.get("header") or (list(rows[0].keys()) if rows else [])
        query_lower = query.lower()
        phrases = [phrase for phrase in FIN_PHRASES if phrase in query_lower]
        tokens = [token for token in content_tokens(query) if len(token) > 2]
        numbers = re.findall(r"\d[\d,.]*", query)

        focus = []
        for row in rows:
            flat = " ".join(str(value) for value in row.values()).lower()
            if any(phrase in flat for phrase in phrases):
                focus.append(row)
        if not focus:
            for row in rows:
                flat = " ".join(str(value) for value in row.values()).lower()
                if any(token in flat for token in tokens) or any(
                    number and number in flat for number in numbers
                ):
                    focus.append(row)
        chosen = focus[:3] if focus else rows[:3]
        lines = [" | ".join(str(col) for col in header)]
        for row in chosen:
            lines.append(" | ".join(str(row.get(col, "")) for col in header))
        return "\n".join(lines)[:max_chars]

    # Legacy pipe-markdown table (used by the older chunker/tests).
    lines = text.splitlines()
    if any(re.match(r"^\|[\s\-:|]+\|$", line.strip()) for line in lines):
        sep_idx = next(
            (
                index
                for index, line in enumerate(lines)
                if re.match(r"^\|[\s\-:|]+\|$", line.strip())
            ),
            None,
        )
        header = lines[: sep_idx + 1] if sep_idx is not None else lines[:1]
        body = lines[sep_idx + 1 :] if sep_idx is not None else lines[1:]
        tokens = [token for token in content_tokens(query) if len(token) > 2]
        focus = [line for line in body if any(token in line.lower() for token in tokens)]
        return "\n".join(header + (focus[:3] if focus else body[:3]))[:max_chars]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    tokens = [token for token in content_tokens(query) if len(token) > 2]
    picked = [sentence for sentence in sentences if any(token in sentence.lower() for token in tokens)]
    excerpt = " ".join(picked[:3]) if picked else text
    return excerpt[:max_chars].strip()
