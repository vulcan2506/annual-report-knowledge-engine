"""Hierarchical retrieval over topic / QnA / description / chunk nodes.

The retrieval flow mirrors the reference project:

1. Route the query against topic (intelligence) nodes.
2. Retrieve at chunk granularity as well.
3. Merge both pools, resolving every node back to its source chunk ids.
4. Re-rank with annual-report signals (line-item phrases, years, scope,
   statement priority, exact row matches).
5. Return citation-ready chunks, or an empty list.

Backends are selectable: HNSW + Chroma + BM25 by default when available, with
BM25 alone as a always-working fallback.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from pathlib import Path
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from . import config
from .text import (
    FIN_PHRASES,
    STATEMENT_HINTS,
    chunk_row_text,
    content_tokens,
    expand_query,
    make_excerpt,
    parse_jsonl_rows,
    tokenize,
)

log = logging.getLogger(__name__)

_NODE_WEIGHTS = {
    "topic": 0.55,
    "intelligence": 0.55,
    "qna": 1.0,
    "description": 0.80,
    "chunk": 1.0,
    "corpus": 1.0,
    "overlap": 0.70,
}


def _load_pickle(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("rb") as handle:
            return pickle.load(handle)
    except Exception:
        return default


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def classify(query: str) -> str:
    lowered = query.lower()
    if any(word in lowered for word in ("overview", "summarize", "summary", "highlights")):
        return "intelligence"
    if any(phrase in lowered for phrase in FIN_PHRASES) or re.search(r"\d", query):
        return "specific"
    return "factual"


class Retriever:
    def __init__(
        self,
        *,
        index_dir: str | Path | None = None,
        chunks: list[dict[str, Any]] | None = None,
        backend: str | None = None,
    ):
        self.index_dir = Path(index_dir) if index_dir else None
        self.backend = (backend or config.RETRIEVAL_BACKEND).lower()
        self.index_meta: dict[str, Any] = {}
        self.parent_meta: list[dict[str, Any]] = []
        self.sub_meta: list[dict[str, Any]] = []
        self.topic_meta: list[dict[str, Any]] = []
        self.chunk_lookup: dict[str, dict[str, Any]] = {}
        self.hnsw = None
        self.hnsw_meta: list[dict[str, Any]] = []
        self.embedder = None
        self.chroma_client = None
        self.chroma_collections: dict[str, Any] = {}

        if self.index_dir and (self.index_dir / "chunk_lookup.pkl").exists():
            self._load_index()
        elif chunks is not None:
            self._build_in_memory(chunks)
        else:
            raise ValueError("Provide index_dir or chunks")

    # ── construction ─────────────────────────────────────────────────────────

    @classmethod
    def from_chunks(
        cls, chunks: list[dict[str, Any]], backend: str | None = None
    ) -> "Retriever":
        return cls(chunks=chunks, backend=backend)

    def _build_in_memory(self, chunks: list[dict[str, Any]]) -> None:
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id", chunk.get("id", "")))
            text = str(chunk.get("text", ""))
            section = str(chunk.get("section_header", chunk.get("section", "")))
            self.chunk_lookup[chunk_id] = {
                **chunk,
                "chunk_id": chunk_id,
                "text": text,
                "section_header": section,
                "section": chunk.get("section") or section,
                "page_start": int(chunk.get("page_start") or 0),
                "page_end": int(chunk.get("page_end") or 0),
                "page_range": str(chunk.get("page_range", "")),
                "type": chunk.get("type")
                or ("table" if text.lstrip().startswith("{") else "text"),
                "rows": chunk.get("rows") or [],
                "header": chunk.get("header") or [],
                "scope": chunk.get("scope", ""),
                "keywords": chunk.get("keywords") or [],
                "master_label": chunk.get("master_label", ""),
            }

        chunk_texts = [
            f"{item['text']} {item['section_header']} {' '.join(item['keywords'])} "
            f"{item['master_label']}"
            for item in self.chunk_lookup.values()
        ]
        self.bm25_chunk = (
            BM25Okapi([tokenize(text) for text in chunk_texts]) if chunk_texts else None
        )
        self.chunk_ids = [item["chunk_id"] for item in self.chunk_lookup.values()]
        self.bm25_topic = None
        self.topic_ids = []

    def _load_index(self) -> None:
        index_dir = self.index_dir
        self.index_meta = _read_json(index_dir / "index_meta.json", {})
        self.chunk_lookup = _load_pickle(index_dir / "chunk_lookup.pkl", {})
        self.parent_meta = _load_pickle(index_dir / "parent_meta.pkl", [])
        self.sub_meta = _load_pickle(index_dir / "sub_meta.pkl", [])
        self.topic_meta = _load_pickle(index_dir / "topic_meta.pkl", [])
        payload = _load_pickle(index_dir / "bm25.pkl", {})

        topic_docs = payload.get("topic_docs", [])
        chunk_docs = payload.get("chunk_docs", [])
        self.topic_ids = payload.get("topic_ids", list(range(len(topic_docs))))
        self.chunk_ids = payload.get("chunk_ids", list(self.chunk_lookup.keys()))
        self.bm25_topic = BM25Okapi(topic_docs) if topic_docs else None
        self.bm25_chunk = BM25Okapi(chunk_docs) if chunk_docs else None

        # HNSW
        want_hnsw = self.backend in ("auto", "hnsw", "hybrid")
        if want_hnsw and (index_dir / "hnsw.bin").exists():
            try:
                import hnswlib

                dimension = int(
                    self.index_meta.get("hnsw", {}).get("dimension")
                    or config.EMBED_DIM
                )
                self.hnsw = hnswlib.Index(space="cosine", dim=dimension)
                self.hnsw.load_index(str(index_dir / "hnsw.bin"))
                self.hnsw.set_ef(config.HNSW_EF_QUERY)
                self.hnsw_meta = _load_pickle(index_dir / "hnsw_meta.pkl", [])
                log.info("HNSW loaded: %d nodes", len(self.hnsw_meta))
            except Exception as exc:
                log.warning("HNSW unavailable at query time: %s", exc)
                self.hnsw = None

        # Chroma
        want_chroma = self.backend in ("auto", "chroma", "hybrid")
        if want_chroma and config.ENABLE_CHROMA:
            chroma_dir = index_dir / "chroma_db"
            if chroma_dir.exists():
                try:
                    import chromadb

                    self.chroma_client = chromadb.PersistentClient(
                        path=str(chroma_dir)
                    )
                    for key, name in config.CHROMA_COLLECTIONS.items():
                        try:
                            self.chroma_collections[key] = (
                                self.chroma_client.get_collection(name)
                            )
                        except Exception:
                            pass
                    if self.chroma_collections:
                        log.info(
                            "Chroma loaded: %s", ", ".join(self.chroma_collections)
                        )
                except Exception as exc:
                    log.warning("Chroma unavailable at query time: %s", exc)
                    self.chroma_collections = {}

        if self.hnsw is not None or self.chroma_collections:
            from .embeddings import get_embedder

            self.embedder = get_embedder()

    # ── vector / lexical node search ─────────────────────────────────────────

    def _query_embedding(self, query: str):
        if self.embedder is None:
            from .embeddings import get_embedder

            self.embedder = get_embedder()
        return self.embedder.encode([query])[0]

    def _hnsw_hits(self, query: str) -> list[tuple[float, dict[str, Any]]]:
        if self.hnsw is None or not self.hnsw_meta:
            return []
        try:
            count = min(config.TOP_K_HNSW, len(self.hnsw_meta))
            labels, distances = self.hnsw.knn_query(
                self._query_embedding(query).reshape(1, -1), k=count
            )
            hits = []
            for label, distance in zip(labels[0], distances[0]):
                meta = self.hnsw_meta[int(label)]
                score = max(0.0, 1.0 - float(distance))
                hits.append((score, {**meta, "source": "hnsw"}))
            return hits
        except Exception as exc:
            log.warning("HNSW query failed: %s", exc)
            return []

    def _chroma_hits(self, query: str) -> list[tuple[float, dict[str, Any]]]:
        if not self.chroma_collections:
            return []
        try:
            embedding = self._query_embedding(query).tolist()
        except Exception:
            return []

        hits: list[tuple[float, dict[str, Any]]] = []
        for key, collection in self.chroma_collections.items():
            try:
                result = collection.query(
                    query_embeddings=[embedding],
                    n_results=config.TOP_K_HNSW,
                    include=["metadatas", "distances"],
                )
            except Exception as exc:
                log.debug("Chroma query failed for %s: %s", key, exc)
                continue
            metadatas = (result.get("metadatas") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            for metadata, distance in zip(metadatas, distances):
                metadata = metadata or {}
                if key == "corpus" or key == "overlap":
                    chunk_ids = [str(metadata.get("chunk_id", ""))]
                else:
                    chunk_ids = [
                        value
                        for value in str(metadata.get("chunk_ids", "")).split(",")
                        if value
                    ]
                if not any(chunk_ids):
                    continue
                hits.append(
                    (
                        max(0.0, 1.0 - float(distance)),
                        {
                            "chunk_ids": chunk_ids,
                            "type": key,
                            "label": metadata.get("label") or metadata.get("section", ""),
                            "source": "chroma",
                        },
                    )
                )
        return hits

    def _bm25_hits(self, query: str) -> list[tuple[float, dict[str, Any]]]:
        expanded, _years = expand_query(query)
        if not expanded:
            return []
        hits: list[tuple[float, dict[str, Any]]] = []

        if self.bm25_topic is not None and self.topic_meta:
            scores = self.bm25_topic.get_scores(expanded)
            maximum = max(scores) if len(scores) else 0.0
            if maximum > 0:
                order = sorted(
                    range(len(scores)), key=lambda index: scores[index], reverse=True
                )[: config.TOP_K_HNSW]
                for index in order:
                    if index >= len(self.topic_meta):
                        continue
                    meta = self.topic_meta[index]
                    hits.append(
                        (
                            float(scores[index]) / maximum,
                            {
                                "chunk_ids": meta.get("chunk_ids", []),
                                "type": "topic",
                                "label": meta.get("label", ""),
                                "parent_idx": meta.get("parent_idx", 0),
                                "sub_idx": meta.get("sub_idx", 0),
                                "topic_idx": meta.get("topic_idx", index),
                                "source": "bm25-topic",
                            },
                        )
                    )

        if self.bm25_chunk is not None:
            scores = self.bm25_chunk.get_scores(expanded)
            maximum = max(scores) if len(scores) else 0.0
            if maximum > 0:
                order = sorted(
                    range(len(scores)), key=lambda index: scores[index], reverse=True
                )[: config.TOP_K_HNSW]
                for index in order:
                    if index >= len(self.chunk_ids):
                        continue
                    hits.append(
                        (
                            float(scores[index]) / maximum,
                            {
                                "chunk_ids": [self.chunk_ids[index]],
                                "type": "chunk",
                                "label": "",
                                "source": "bm25-chunk",
                            },
                        )
                    )
        return hits

    # ── merge + rerank ───────────────────────────────────────────────────────

    def _candidate_scores(self, query: str) -> tuple[dict[str, float], dict[str, str]]:
        candidates: dict[str, float] = {}
        sources: dict[str, str] = {}

        all_hits = (
            self._bm25_hits(query)
            + self._hnsw_hits(query)
            + self._chroma_hits(query)
        )
        for node_score, meta in all_hits:
            weight = _NODE_WEIGHTS.get(str(meta.get("type", "")), 0.6)
            for chunk_id in meta.get("chunk_ids", []):
                chunk_id = str(chunk_id)
                if chunk_id not in self.chunk_lookup:
                    continue
                value = float(node_score) * weight
                if value > candidates.get(chunk_id, -1.0):
                    candidates[chunk_id] = value
                    sources[chunk_id] = str(meta.get("source", meta.get("type", "")))
        return candidates, sources

    def _rerank(
        self,
        query: str,
        candidates: dict[str, float],
        sources: dict[str, str],
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        query_lower = query.lower()
        expanded, years = expand_query(query)
        query_tokens = set(content_tokens(query))
        wants_consolidated = "consolidated" in query_lower
        wants_standalone = "standalone" in query_lower
        wants_table = bool(years) or bool(re.search(r"\d", query)) or any(
            word in query_lower
            for word in (
                "revenue",
                "profit",
                "assets",
                "liabilities",
                "expense",
                "income",
                "dividend",
            )
        )
        query_phrases = [phrase for phrase in FIN_PHRASES if phrase in query_lower]

        ranked: list[tuple[float, dict[str, Any], str]] = []
        for chunk_id, base in candidates.items():
            chunk = self.chunk_lookup.get(chunk_id)
            if not chunk:
                continue
            section = str(chunk.get("section", "") or chunk.get("section_header", ""))
            section_lower = section.lower()
            haystack = (
                f"{section} {chunk.get('section_header', '')} "
                f"{chunk.get('text', '')} {' '.join(chunk.get('keywords', []))}"
            ).lower()
            row_text = chunk_row_text(chunk)
            score = float(base) * 10.0

            for phrase in query_phrases:
                if phrase in row_text:
                    score += 8.0
                elif phrase in haystack:
                    score += 5.0
                if phrase in section_lower:
                    score += 4.0

            is_table = chunk.get("type") == "table"
            if is_table:
                score += 1.5
                if wants_table:
                    score += 0.5
                if years and any(year.lower() in haystack for year in years):
                    score += 0.6
                if not row_text and query_phrases:
                    score -= 1.0

            is_statement = any(hint in section_lower for hint in STATEMENT_HINTS)
            if is_statement:
                score += 2.0
            elif query_phrases and "notes" not in section_lower:
                score -= 3.0
            if "function-wise" in section_lower or "function wise" in section_lower:
                score -= 2.0
            if re.match(r"^\d+(\.\d+)*\s", section):
                score -= 0.5
            if "five year" in section_lower or "5-year" in section_lower:
                score -= 1.0

            scope_text = f"{chunk.get('scope', '')} {section}".lower()
            scope_consolidated = "consolidated" in scope_text
            scope_standalone = "standalone" in scope_text
            if wants_standalone:
                score += 4.0 if scope_standalone else (-2.0 if scope_consolidated else 0.0)
            elif wants_consolidated:
                score += 4.0 if scope_consolidated else (-2.0 if scope_standalone else 0.0)
            else:
                score += 3.0 if scope_consolidated else (-3.0 if scope_standalone else 0.0)

            section_tokens = set(content_tokens(section))
            score += 0.05 * len(section_tokens.intersection(query_tokens))

            if query_phrases and all(phrase in row_text for phrase in query_phrases):
                score += 4.0

            source = sources.get(chunk_id, "")
            if source.startswith("qna") or "qna" in source:
                score += 0.8
            elif source in ("hnsw", "chroma"):
                score += 0.2

            ranked.append((score, chunk, source))

        ranked.sort(key=lambda item: item[0], reverse=True)
        results = [
            {"score": round(score, 4), "chunk": chunk, "source": source}
            for score, chunk, source in ranked
            if score > 0
        ]

        if wants_standalone:
            results = [
                result
                for result in results
                if str(result["chunk"].get("scope", "")).lower() != "consolidated"
            ]
        elif wants_consolidated:
            results = [
                result
                for result in results
                if str(result["chunk"].get("scope", "")).lower() != "standalone"
            ]

        # If a primary statement has the exact line item, hide duplicates from
        # segment/summary pages so the answer cites the authoritative table.
        if query_phrases and "segment" not in query_lower:
            primary = [
                result
                for result in results
                if result["chunk"].get("type") == "table"
                and any(
                    hint in str(result["chunk"].get("section", "")).lower()
                    for hint in STATEMENT_HINTS
                )
                and all(
                    phrase in chunk_row_text(result["chunk"])
                    for phrase in query_phrases
                )
            ]
            if primary:
                results = [
                    result
                    for result in results
                    if not (
                        result["chunk"].get("type") == "table"
                        and not any(
                            hint in str(result["chunk"].get("section", "")).lower()
                            for hint in STATEMENT_HINTS
                        )
                        and "notes" not in str(result["chunk"].get("section", "")).lower()
                    )
                ]

        return results

    # ── public API ───────────────────────────────────────────────────────────

    def search(self, query: str, k: int | None = None) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        candidates, sources = self._candidate_scores(query)
        results = self._rerank(query, candidates, sources)
        return results[: (k or config.TOP_K_FINAL)]

    def retrieve(self, query: str, k: int | None = None) -> dict[str, Any]:
        hits = self.search(query, k=k)
        return {
            "query": query,
            "intent": classify(query),
            "chunks": [hit["chunk"] for hit in hits],
            "scores": [hit["score"] for hit in hits],
            "path": {
                "backend": "hnsw+chroma+bm25"
                if self.hnsw is not None and self.chroma_collections
                else "hnsw+bm25"
                if self.hnsw is not None
                else "chroma+bm25"
                if self.chroma_collections
                else "bm25",
                "hnsw_nodes": len(self.hnsw_meta),
                "chroma_collections": list(self.chroma_collections),
                "topic_nodes": len(self.topic_meta),
                "hot": [hit["source"] for hit in hits[:5]],
            },
            "context": self.format_context(hits),
        }

    def format_context(self, hits: list[dict[str, Any]]) -> str:
        blocks = []
        for index, hit in enumerate(hits, start=1):
            chunk = hit["chunk"]
            blocks.append(
                f"[E{index}] section={chunk.get('section_header', '')} | "
                f"pages={chunk.get('page_range', '')} | "
                f"scope={chunk.get('scope') or 'unspecified'} | "
                f"type={chunk.get('type', '')}\n"
                f"{chunk.get('text', '')}"
            )
        return "\n\n".join(blocks)


def has_exact_row_match(chunks: list[dict[str, Any]], query: str) -> bool:
    query_lower = query.lower()
    phrases = [phrase for phrase in FIN_PHRASES if phrase in query_lower]
    if not phrases:
        return False
    for chunk in chunks:
        row_text = chunk_row_text(chunk)
        if all(phrase in row_text for phrase in phrases):
            return True
    return False


__all__ = [
    "Retriever",
    "classify",
    "has_exact_row_match",
    "make_excerpt",
    "parse_jsonl_rows",
]
