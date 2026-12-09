"""Lightweight, dependency-safe hybrid retrieval.

BM25 is the backbone (no embedding stack, no model downloads), with
domain-aware query expansion and small boosts for the things that matter in
annual reports: consolidated vs standalone scope, financial tables, and the
fiscal years named in the question.
"""

from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

_STOP = {
    "the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are",
    "was", "were", "what", "which", "how", "much", "many", "did", "does", "do",
    "as", "at", "by", "with", "from", "that", "this", "it", "its", "be", "been",
    "please", "tell", "me", "about", "according", "report", "annual",
}

_SYNONYMS = {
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

_YEAR_RE = re.compile(r"(?:fy\s*)?(20\d{2})(?:\s*[-/]\s*(\d{2}))?", re.I)

# Canonical line items. An exact phrase in a table row is a much stronger
# signal than a loose BM25 term match in narrative prose.
_FIN_PHRASES = (
    "revenue from operations",
    "total income",
    "other income",
    "total expenses",
    "employee benefit expenses",
    "profit before tax",
    "profit for the year",
    "profit after tax",
    "earnings per share",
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
)

_STATEMENT_HINTS = (
    "statement of profit and loss",
    "statement of financial position",
    "balance sheet",
    "cash flow statement",
    "statement of cash flows",
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in _STOP]


def expand_query(query: str) -> tuple[list[str], set[str]]:
    """Return (expanded tokens, explicit year tokens)."""
    tokens = _content_tokens(query)
    expanded = list(tokens)
    for token in tokens:
        expanded.extend(_SYNONYMS.get(token, []))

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
            yrs = token[2:]
            if len(yrs) == 4:
                years.add(yrs)
            elif len(yrs) == 2:
                years.add(f"20{yrs}")
    return expanded, years


class Retriever:
    def __init__(self, chunks: list[dict[str, Any]]):
        self.chunks = chunks
        self._docs = [
            _content_tokens(c["text"] + " " + c.get("section", "")) for c in chunks
        ]
        self._bm25 = BM25Okapi(self._docs) if self._docs else None

    def search(self, query: str, k: int = 8) -> list[dict[str, Any]]:
        if not self._bm25 or not self.chunks:
            return []

        expanded, years = expand_query(query)
        if not expanded:
            return []

        base_scores = self._bm25.get_scores(expanded)
        max_base = max(base_scores) if len(base_scores) else 0.0

        query_lower = query.lower()
        wants_consolidated = "consolidated" in query_lower
        wants_standalone = "standalone" in query_lower
        wants_table = bool(years) or bool(re.search(r"\d", query)) or any(
            w in query_lower
            for w in ("revenue", "profit", "assets", "liabilities", "expense", "income", "dividend")
        )

        query_phrases = [p for p in _FIN_PHRASES if p in query_lower]
        query_tokens = set(_content_tokens(query))

        ranked: list[tuple[float, dict]] = []
        for chunk, base in zip(self.chunks, base_scores):
            section = chunk.get("section", "")
            subsection = chunk.get("subsection", "")
            section_l = section.lower()
            haystack = f"{section} {subsection} {chunk['text']}".lower()

            # Normalise BM25 so long narrative chunks cannot dominate by length.
            score = (float(base) / max_base * 10.0) if max_base > 0 else 0.0

            row_text = ""
            if chunk["type"] == "table":
                row_text = " ".join(" ".join(row) for row in chunk.get("rows", [])).lower()

            # Exact financial line-item signals.
            for phrase in query_phrases:
                if phrase in row_text:
                    score += 8.0
                elif phrase in haystack:
                    score += 5.0
                if phrase in section_l:
                    score += 4.0

            # Table structure itself matters for numeric/financial questions.
            if chunk["type"] == "table":
                score += 1.5
                if wants_table:
                    score += 0.5
                if years and any(year.lower() in haystack for year in years):
                    score += 0.5
                if not row_text and query_phrases:
                    score -= 1.0

            # Primary statements beat notes, summaries and function-wise tables.
            is_statement = any(hint in section_l for hint in _STATEMENT_HINTS)
            if is_statement:
                score += 2.0
            elif query_phrases and "notes" not in section_l:
                # Segment/summary pages can repeat a line item; keep them behind
                # the primary statements unless the question asks for a segment.
                score -= 3.0
            if "function-wise" in section_l or "function wise" in section_l:
                score -= 2.0
            if re.match(r"^\d+(\.\d+)*\s", section):
                score -= 0.5
            if "five year" in section_l or "5-year" in section_l or "five-year" in section_l:
                score -= 1.0

            # Scope: annual reports lead with consolidated statements, so default
            # to consolidated unless the question explicitly says standalone.
            scope_text = f"{chunk.get('scope', '')} {section}".lower()
            scope_consolidated = "consolidated" in scope_text
            scope_standalone = "standalone" in scope_text
            if wants_standalone:
                score += 4.0 if scope_standalone else (-2.0 if scope_consolidated else 0.0)
            elif wants_consolidated:
                score += 4.0 if scope_consolidated else (-2.0 if scope_standalone else 0.0)
            else:
                score += 3.0 if scope_consolidated else (-3.0 if scope_standalone else 0.0)

            # Small lexical overlap signal for section names.
            section_tokens = set(_content_tokens(section))
            score += 0.05 * len(section_tokens.intersection(query_tokens))

            ranked.append((score, chunk))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        for score, chunk in ranked[:k]:
            if score <= 0:
                continue
            results.append({"score": round(score, 4), "chunk": chunk})

        # Explicit scope requests must not be diluted by the other statement.
        if wants_standalone:
            results = [
                r
                for r in results
                if r["chunk"].get("scope", "").lower() != "consolidated"
            ]
        elif wants_consolidated:
            results = [
                r
                for r in results
                if r["chunk"].get("scope", "").lower() != "standalone"
            ]

        # If a primary statement has the exact line item, hide repeated figures
        # from segment/summary pages so the model cites the authoritative table.
        if query_phrases and "segment" not in query_lower:
            def _row_text(chunk: dict) -> str:
                return " ".join(
                    " ".join(row) for row in chunk.get("rows", [])
                ).lower()

            primary = [
                r
                for r in results
                if r["chunk"]["type"] == "table"
                and any(h in r["chunk"].get("section", "").lower() for h in _STATEMENT_HINTS)
                and any(p in _row_text(r["chunk"]) for p in query_phrases)
            ]
            if primary:
                results = [
                    r
                    for r in results
                    if not (
                        r["chunk"]["type"] == "table"
                        and not any(
                            h in r["chunk"].get("section", "").lower()
                            for h in _STATEMENT_HINTS
                        )
                        and "notes" not in r["chunk"].get("section", "").lower()
                    )
                ]
                has_consolidated = any(
                    r["chunk"].get("scope", "").lower() == "consolidated"
                    for r in primary
                )
                if has_consolidated and not wants_standalone:
                    results = [
                        r
                        for r in results
                        if not (
                            r["chunk"]["type"] == "table"
                            and r["chunk"].get("scope", "").lower() == "standalone"
                        )
                    ]

        return results


def has_exact_row_match(chunks: list[dict[str, Any]], query: str) -> bool:
    """True when a table row literally contains every requested line item."""
    query_lower = query.lower()
    phrases = [p for p in _FIN_PHRASES if p in query_lower]
    if not phrases:
        return False
    for chunk in chunks:
        if chunk.get("type") != "table":
            continue
        row_text = " ".join(" ".join(row) for row in chunk.get("rows", [])).lower()
        if all(phrase in row_text for phrase in phrases):
            return True
    return False


def make_excerpt(chunk: dict[str, Any], query: str, max_chars: int = 700) -> str:
    """Return a verbatim excerpt from the chunk, focused on the question."""
    text = chunk["text"]
    lines = text.splitlines()
    if not lines:
        return ""

    q_tokens = [t for t in _content_tokens(query) if len(t) > 2]
    q_numbers = re.findall(r"\d[\d,.]*", query)

    if chunk["type"] == "table":
        sep_idx = None
        for i, line in enumerate(lines):
            cells = [cell.strip() for cell in line.split("|")]
            if cells and any(cell == "---" for cell in cells) and all(
                cell in ("---", "") for cell in cells
            ):
                sep_idx = i
                break

        header = lines[:sep_idx] if sep_idx is not None else lines[:2]
        body = lines[sep_idx + 1 :] if sep_idx is not None else lines[1:]

        query_phrases = [p for p in _FIN_PHRASES if p in query.lower()]
        focus = [
            line for line in body if any(phrase in line.lower() for phrase in query_phrases)
        ]
        if not focus:
            focus = [
                line
                for line in body
                if any(token in line.lower() for token in q_tokens)
                or any(num and num in line for num in q_numbers)
            ]

        chosen = header + focus if focus else lines[: min(len(lines), 8)]
        return "\n".join(chosen)[:max_chars]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    picked = [
        s for s in sentences if any(token in s.lower() for token in q_tokens)
    ]
    excerpt = " ".join(picked[:3]) if picked else text
    return excerpt[:max_chars].strip()
