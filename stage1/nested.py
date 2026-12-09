"""Build the three-level taxonomy consumed by the retrieval layer.

Shape mirrors ``enterprise_nested_topics.json`` from Stage 1:

    taxonomy[]
      parent_category_name / parent_category_description
      sub_categories[]
        sub_category_name / sub_category_description
        topics[]
          master_label, description, summarized_description,
          grounded_summary, keywords, source_docs, chunk_ids, qna

The grouping is deterministic and based on annual-report vocabulary. That
keeps the hierarchy auditable and avoids another LLM dependency during
indexing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_PARENTS: list[tuple[str, tuple[str, ...], str]] = [
    (
        "Financial Statements",
        (
            "statement of profit and loss",
            "statement of financial position",
            "balance sheet",
            "cash flow",
            "financial statements",
            "notes to",
            "notes forming",
        ),
        "Primary financial statements and the notes that support them.",
    ),
    (
        "Business Performance",
        (
            "revenue",
            "income",
            "sales",
            "expense",
            "cost",
            "profit",
            "earnings",
            "ebitda",
            "margin",
            "segment",
            "dividend",
            "eps",
        ),
        "Revenue, costs, profitability, segments and shareholder returns.",
    ),
    (
        "Financial Position",
        (
            "asset",
            "liabilit",
            "equity",
            "borrow",
            "debt",
            "cash",
            "receivable",
            "payable",
            "inventory",
            "investment",
        ),
        "Assets, liabilities, equity, debt and liquidity.",
    ),
    (
        "Governance & Risk",
        (
            "auditor",
            "audit",
            "governance",
            "risk",
            "board",
            "committee",
            "internal control",
            "compliance",
            "related party",
        ),
        "Audit, board governance, risk management and controls.",
    ),
    (
        "Corporate Overview",
        (
            "director",
            "management",
            "business",
            "employee",
            "subsidiar",
            "csr",
            "sustainab",
            "human resource",
            "corporate",
        ),
        "Business overview, people, subsidiaries and sustainability.",
    ),
]

_SUBS: list[tuple[str, tuple[str, ...]]] = [
    ("Statement of Profit and Loss", ("profit and loss", "profit & loss", "income statement")),
    ("Balance Sheet", ("balance sheet", "financial position")),
    ("Cash Flow Statement", ("cash flow", "cash flows")),
    ("Notes to Financial Statements", ("notes to", "notes forming")),
    ("Revenue & Income", ("revenue", "income", "sales", "turnover")),
    ("Expenses & Costs", ("expense", "cost", "depreciation", "finance cost")),
    ("Profit, EPS & Dividends", ("profit", "earnings", "eps", "dividend", "margin")),
    ("Assets", ("asset", "receivable", "inventory", "investment")),
    ("Liabilities, Equity & Borrowings", ("liabilit", "equity", "borrow", "debt", "payable")),
    ("Segments", ("segment",)),
    ("Auditors & Audit", ("auditor", "audit")),
    ("Risk & Internal Controls", ("risk", "internal control", "compliance")),
    ("Corporate Governance", ("governance", "board", "committee")),
    ("Employees & People", ("employee", "human resource", "people")),
]


def _matches(text: str, hints: tuple[str, ...]) -> bool:
    return any(hint in text for hint in hints)


def _parent_for(label: str) -> tuple[str, str]:
    text = label.lower()
    for name, hints, description in _PARENTS:
        if _matches(text, hints):
            return name, description
    return "Other Disclosures", "Remaining disclosures and supporting information."


def _sub_for(label: str) -> str:
    text = label.lower()
    for name, hints in _SUBS:
        if _matches(text, hints):
            return name
    return "Other Topics"


def _keywords(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return ""


def _topic_from_row(row: dict[str, Any]) -> dict[str, Any]:
    docs = row.get("_docs") or [
        doc.strip()
        for doc in str(row.get("source_docs", "")).split("|")
        if doc.strip()
    ]
    chunk_groups = row.get("_chunk_groups")
    if not chunk_groups:
        raw = str(row.get("chunk_ids", ""))
        chunk_groups = [
            [part.strip() for part in bracket.strip("[]").split(",") if part.strip()]
            for bracket in raw.split("] | [")
        ]

    qna_raw = row.get("qna", "")
    if isinstance(qna_raw, str) and qna_raw.strip():
        try:
            qna = json.loads(qna_raw)
        except json.JSONDecodeError:
            qna = {}
    elif isinstance(qna_raw, dict):
        qna = qna_raw
    else:
        qna = {}

    return {
        "master_label": row.get("master_label", "General"),
        "description": row.get("description", ""),
        "summarized_description": row.get("summarized_description", ""),
        "grounded_summary": row.get("grounded_summary", ""),
        "keywords": _keywords(row.get("keywords", "")),
        "source_docs": docs,
        "chunk_ids": [
            "[" + ", ".join(group) + "]" for group in chunk_groups if group
        ],
        "qna": qna,
    }


def build_taxonomy(registry_rows: list[dict[str, Any]]) -> dict[str, Any]:
    parents: dict[str, dict[str, Any]] = {}

    for row in registry_rows:
        label = str(row.get("master_label", "General"))
        parent_name, parent_description = _parent_for(label)
        sub_name = _sub_for(label)

        parent = parents.setdefault(
            parent_name,
            {
                "parent_category_name": parent_name,
                "parent_category_description": parent_description,
                "sub_categories": {},
            },
        )
        sub = parent["sub_categories"].setdefault(
            sub_name,
            {
                "sub_category_name": sub_name,
                "sub_category_description": f"{sub_name} under {parent_name}.",
                "topics": [],
            },
        )
        sub["topics"].append(_topic_from_row(row))

    taxonomy = []
    for parent in parents.values():
        subs = list(parent["sub_categories"].values())
        subs.sort(key=lambda sub: (-len(sub["topics"]), sub["sub_category_name"]))
        for sub in subs:
            sub["topics"].sort(key=lambda topic: topic["master_label"].lower())
        taxonomy.append(
            {
                "parent_category_name": parent["parent_category_name"],
                "parent_category_description": parent["parent_category_description"],
                "sub_categories": subs,
            }
        )
    taxonomy.sort(key=lambda parent: parent["parent_category_name"])
    return {"taxonomy": taxonomy}


def save_taxonomy(taxonomy: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(taxonomy, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def run_enterprise_pipeline(
    registry_rows: list[dict[str, Any]], output_path: str | Path
) -> dict[str, Any]:
    taxonomy = build_taxonomy(registry_rows)
    save_taxonomy(taxonomy, output_path)
    return taxonomy


def save_parent_clusters(taxonomy: dict[str, Any], output_path: str | Path) -> Path:
    """Small companion file mirroring Stage 1's parent relationship artifact."""
    clusters = []
    for parent in taxonomy.get("taxonomy", []):
        labels = [
            topic["master_label"]
            for sub in parent.get("sub_categories", [])
            for topic in sub.get("topics", [])
        ]
        for label in labels:
            clusters.append(
                {
                    "parent_category": parent["parent_category_name"],
                    "topic": label,
                    "relationship": "member_of",
                }
            )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"clusters": clusters}, indent=2), encoding="utf-8")
    return path


def slugify(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return text or "topic"
