"""Build the retrieval index for one document/corpus.

Mirrors the reference ``retrieval_layer/build_index.py``:

* four node types are indexed — topic summary, QnA question, per-chunk
  description and raw chunk text;
* ``parent_meta.pkl`` / ``sub_meta.pkl`` describe the taxonomy;
* ``hnsw_meta.pkl`` maps every vector id to its parent/sub/topic and chunk ids;
* ``chunk_lookup.pkl`` resolves retrieved chunk ids to citation-ready text;
* the same nodes are also written to Chroma collections.

BM25 is always built as a fast, dependency-free fallback. HNSW and Chroma are
built when their packages are available; failures are recorded in
``index_meta.json`` instead of aborting the index.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import config
from .text import tokenize

log = logging.getLogger(__name__)


# ── Helpers ──────────────────────────────────────────────────────────────────


def parse_chunk_ids(raw: Any) -> list[str]:
    ids: list[str] = []
    for item in raw if isinstance(raw, list) else [raw]:
        for value in re.findall(r"\d+", str(item)):
            if value not in ids:
                ids.append(value)
    return ids


def parse_brackets(raw: Any) -> list[list[str]]:
    """Parse ``"[a | b] | [c]"`` into ``[["a", "b"], ["c"]]``."""
    if not raw:
        return []
    text = str(raw).strip()
    parts = re.split(r"\]\s*\|\s*\[", text.strip("[]"))
    return [
        [item.strip() for item in part.split(" | ") if item.strip()]
        for part in parts
    ]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _save_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def chunk_to_lookup(chunk: dict[str, Any]) -> dict[str, Any]:
    chunk_id = str(chunk.get("chunk_id", ""))
    text = str(chunk.get("text", ""))
    section_header = str(chunk.get("section_header", ""))
    return {
        "chunk_id": chunk_id,
        "text": text,
        "section_header": section_header,
        "source_doc": str(chunk.get("source_doc", "")),
        "page_range": str(chunk.get("page_range", "")),
        "type": chunk.get("type") or ("table" if text.lstrip().startswith("{") else "text"),
        "section": chunk.get("section") or re.sub(
            r"\s*\(Table\)\s*$", "", section_header, flags=re.I
        ).strip(),
        "scope": chunk.get("scope", ""),
        "page_start": int(chunk.get("page_start") or 0),
        "page_end": int(chunk.get("page_end") or 0),
        "header": chunk.get("header") or [],
        "rows": chunk.get("rows") or [],
        "keywords": chunk.get("keywords") or [],
        "master_label": chunk.get("master_label", ""),
        "description": chunk.get("description", ""),
        "qna": chunk.get("qna") or [],
        "text_quality_score": chunk.get("text_quality_score", 0),
    }


def _topic_text(topic: dict[str, Any]) -> str:
    label = str(topic.get("master_label", ""))
    summary = str(
        topic.get("grounded_summary")
        or topic.get("summarized_description")
        or topic.get("description", "")
    )
    keywords = topic.get("keywords", "")
    if isinstance(keywords, list):
        keywords = ", ".join(str(item) for item in keywords)
    return f"{label}. {summary} {keywords}".strip()[:2400]


def _description_nodes(
    topic: dict[str, Any], chunk_groups: list[list[str]]
) -> list[tuple[str, list[str]]]:
    nodes: list[tuple[str, list[str]]] = []
    brackets = parse_brackets(topic.get("description", ""))
    for bracket_index, descriptions in enumerate(brackets):
        if bracket_index >= len(chunk_groups):
            break
        group = chunk_groups[bracket_index]
        for desc, chunk_id in zip(descriptions, group):
            if desc:
                nodes.append((desc, [chunk_id]))
    return nodes


def _qna_nodes(
    topic: dict[str, Any],
    docs: list[str],
    chunk_groups: list[list[str]],
    all_chunk_ids: list[str],
) -> list[tuple[str, list[str]]]:
    nodes: list[tuple[str, list[str]]] = []
    qna = topic.get("qna", {})
    if not isinstance(qna, dict):
        return nodes
    for doc, pairs in qna.items():
        try:
            doc_index = docs.index(doc)
            chunk_ids = chunk_groups[doc_index]
        except (ValueError, IndexError):
            chunk_ids = all_chunk_ids
        for pair in pairs:
            question = str(pair.get("q", "")).strip()
            if question:
                nodes.append((question, list(chunk_ids)))
    return nodes


# ── BM25 payload ─────────────────────────────────────────────────────────────


def _bm25_payload(
    topic_texts: list[str], chunk_texts: list[str]
) -> dict[str, Any]:
    return {
        "topic_docs": [tokenize(text) for text in topic_texts],
        "chunk_docs": [tokenize(text) for text in chunk_texts],
    }


# ── HNSW ─────────────────────────────────────────────────────────────────────


def _build_hnsw(
    texts: list[str], meta: list[dict[str, Any]], index_dir: Path
) -> dict[str, Any]:
    try:
        import hnswlib
        from .embeddings import get_embedder

        embedder = get_embedder()
        embeddings = embedder.encode(texts)
        if len(embeddings) == 0:
            return {"ok": False, "error": "no vectors", "model": embedder.name}
        dimension = int(embeddings.shape[1])
        index = hnswlib.Index(space="cosine", dim=dimension)
        index.init_index(
            max_elements=max(len(embeddings), 100),
            M=config.HNSW_M,
            ef_construction=config.HNSW_EF_CONSTRUCTION,
        )
        index.add_items(embeddings, list(range(len(embeddings))))
        index.set_ef(config.HNSW_EF_QUERY)
        index.save_index(str(index_dir / "hnsw.bin"))
        _save_pickle(index_dir / "hnsw_meta.pkl", meta)
        _write_json(
            index_dir / "hnsw_meta.json",
            [
                {**item, "text": text[:300]}
                for item, text in zip(meta, texts)
            ],
        )
        _write_json(index_dir / "hnsw_nodes.json", [text[:500] for text in texts])
        return {
            "ok": True,
            "vectors": len(texts),
            "dimension": dimension,
            "model": embedder.name,
        }
    except Exception as exc:
        log.warning("HNSW build failed: %s", exc)
        return {"ok": False, "error": str(exc)}


# ── Chroma ───────────────────────────────────────────────────────────────────


def _chroma_add(
    collection,
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    embeddings: Any,
    batch_size: int = 256,
) -> None:
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end].tolist(),
        )


def _build_chroma(
    index_dir: Path,
    chunk_lookup: dict[str, Any],
    topic_nodes: list[dict[str, Any]],
    topic_texts: list[str],
    hnsw_texts: list[str],
    hnsw_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    if not config.ENABLE_CHROMA:
        return {"ok": False, "error": "disabled"}
    try:
        import chromadb
        from .embeddings import get_embedder

        embedder = get_embedder()
        chroma_dir = index_dir / "chroma_db"
        chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(chroma_dir))

        def fresh(name: str):
            try:
                client.delete_collection(name)
            except Exception:
                pass
            return client.create_collection(
                name=name, metadata={"hnsw:space": "cosine"}
            )

        # corpus: every filtered chunk
        corpus = fresh(config.CHROMA_COLLECTIONS["corpus"])
        chunk_items = list(chunk_lookup.values())
        chunk_ids = [f"chunk:{item['chunk_id']}" for item in chunk_items]
        chunk_docs = [item["text"][:4000] for item in chunk_items]
        chunk_meta = [
            {
                "chunk_id": item["chunk_id"],
                "section": item["section_header"][:300],
                "source_doc": item["source_doc"],
                "page_range": item["page_range"],
                "type": item["type"],
                "scope": item["scope"],
                "master_label": item["master_label"][:300],
            }
            for item in chunk_items
        ]
        if chunk_docs:
            corpus_embs = embedder.encode(chunk_docs)
            _chroma_add(corpus, chunk_ids, chunk_docs, chunk_meta, corpus_embs)

        # intelligence: topic summary nodes
        intelligence = fresh(config.CHROMA_COLLECTIONS["intelligence"])
        if topic_texts:
            intel_ids = [f"topic:{index}" for index in range(len(topic_texts))]
            intel_meta = [
                {
                    "label": node["label"][:300],
                    "parent_idx": int(node["parent_idx"]),
                    "sub_idx": int(node["sub_idx"]),
                    "chunk_ids": ",".join(node["chunk_ids"]),
                }
                for node in topic_nodes
            ]
            intel_embs = embedder.encode(topic_texts)
            _chroma_add(intelligence, intel_ids, topic_texts, intel_meta, intel_embs)

        # overlap: raw text chunks (narrative windows)
        overlap = fresh(config.CHROMA_COLLECTIONS["overlap"])
        text_chunks = [item for item in chunk_items if item["type"] != "table"]
        if text_chunks:
            overlap_ids = [f"overlap:{item['chunk_id']}" for item in text_chunks]
            overlap_docs = [item["text"][:4000] for item in text_chunks]
            overlap_meta = [
                {
                    "chunk_id": item["chunk_id"],
                    "section": item["section_header"][:300],
                    "source_doc": item["source_doc"],
                    "page_range": item["page_range"],
                }
                for item in text_chunks
            ]
            overlap_embs = embedder.encode(overlap_docs)
            _chroma_add(overlap, overlap_ids, overlap_docs, overlap_meta, overlap_embs)

        # delta: created even when empty, matching the reference collection set
        fresh(config.CHROMA_COLLECTIONS["delta"])

        return {
            "ok": True,
            "path": str(chroma_dir),
            "collections": {
                "corpus": len(chunk_items),
                "intelligence": len(topic_texts),
                "overlap": len(text_chunks),
                "delta": 0,
            },
        }
    except Exception as exc:
        log.warning("Chroma build failed: %s", exc)
        return {"ok": False, "error": str(exc)}


# ── Main ─────────────────────────────────────────────────────────────────────


def build(output_dir: str | Path, index_dir: str | Path | None = None) -> dict[str, Any]:
    output_dir = Path(output_dir)
    index_dir = Path(index_dir) if index_dir else output_dir / config.INDEX_DIR_NAME
    index_dir.mkdir(parents=True, exist_ok=True)

    filtered_path = output_dir / config.FILTERED_CHUNKS_FILE
    if not filtered_path.exists():
        raise FileNotFoundError(f"Missing {filtered_path}; run Stage 1 first")
    chunks = _read_json(filtered_path)

    taxonomy_path = output_dir / config.TAXONOMY_FILE
    taxonomy = _read_json(taxonomy_path) if taxonomy_path.exists() else {"taxonomy": []}

    # chunk lookup
    chunk_lookup: dict[str, Any] = {}
    for chunk in chunks:
        item = chunk_to_lookup(chunk)
        if item["chunk_id"]:
            chunk_lookup[item["chunk_id"]] = item

    # taxonomy metadata + vector nodes
    parent_meta: list[dict[str, Any]] = []
    sub_meta: list[dict[str, Any]] = []
    topic_meta: list[dict[str, Any]] = []
    topic_nodes: list[dict[str, Any]] = []
    topic_texts: list[str] = []

    hnsw_texts: list[str] = []
    hnsw_meta: list[dict[str, Any]] = []
    seen_chunk_nodes: set[str] = set()

    for parent_idx, parent in enumerate(taxonomy.get("taxonomy", [])):
        parent_record = {
            "name": parent.get("parent_category_name", ""),
            "desc": parent.get("parent_category_description", ""),
            "sub_indices": [],
            "topic_indices": [],
        }
        parent_meta.append(parent_record)

        for sub in parent.get("sub_categories", []):
            sub_idx = len(sub_meta)
            parent_record["sub_indices"].append(sub_idx)
            sub_record = {
                "name": sub.get("sub_category_name", ""),
                "desc": sub.get("sub_category_description", ""),
                "parent_idx": parent_idx,
                "topic_indices": [],
            }
            sub_meta.append(sub_record)

            for topic in sub.get("topics", []):
                topic_idx = len(topic_meta)
                sub_record["topic_indices"].append(topic_idx)
                parent_record["topic_indices"].append(topic_idx)

                label = str(topic.get("master_label", ""))
                docs = topic.get("source_docs", [])
                if not isinstance(docs, list):
                    docs = [str(docs)]
                chunk_groups = [
                    parse_chunk_ids(group) for group in topic.get("chunk_ids", [])
                ]
                all_chunk_ids: list[str] = []
                for group in chunk_groups:
                    for chunk_id in group:
                        if chunk_id not in all_chunk_ids:
                            all_chunk_ids.append(chunk_id)

                text = _topic_text(topic)
                record = {
                    "label": label,
                    "description": topic.get("description", ""),
                    "summarized_description": topic.get("summarized_description", ""),
                    "grounded_summary": topic.get("grounded_summary", ""),
                    "keywords": topic.get("keywords", ""),
                    "source_docs": docs,
                    "chunk_groups": chunk_groups,
                    "chunk_ids": all_chunk_ids,
                    "parent_idx": parent_idx,
                    "sub_idx": sub_idx,
                    "topic_idx": topic_idx,
                    "qna": topic.get("qna", {}),
                }
                topic_meta.append(record)
                topic_nodes.append(record)
                topic_texts.append(text)
                hnsw_texts.append(text)
                hnsw_meta.append(
                    {
                        "parent_idx": parent_idx,
                        "sub_idx": sub_idx,
                        "topic_idx": topic_idx,
                        "chunk_ids": all_chunk_ids,
                        "type": "topic",
                        "label": label,
                        "qna_q": None,
                    }
                )

                for desc, ids in _description_nodes(topic, chunk_groups):
                    hnsw_texts.append(desc)
                    hnsw_meta.append(
                        {
                            "parent_idx": parent_idx,
                            "sub_idx": sub_idx,
                            "topic_idx": topic_idx,
                            "chunk_ids": ids,
                            "type": "description",
                            "label": label,
                            "qna_q": None,
                        }
                    )

                for question, ids in _qna_nodes(
                    topic, docs, chunk_groups, all_chunk_ids
                ):
                    hnsw_texts.append(question)
                    hnsw_meta.append(
                        {
                            "parent_idx": parent_idx,
                            "sub_idx": sub_idx,
                            "topic_idx": topic_idx,
                            "chunk_ids": ids,
                            "type": "qna",
                            "label": label,
                            "qna_q": question,
                        }
                    )

                for chunk_id in all_chunk_ids:
                    if chunk_id in seen_chunk_nodes:
                        continue
                    item = chunk_lookup.get(chunk_id)
                    if not item:
                        continue
                    seen_chunk_nodes.add(chunk_id)
                    hnsw_texts.append(item["text"][:1000])
                    hnsw_meta.append(
                        {
                            "parent_idx": parent_idx,
                            "sub_idx": sub_idx,
                            "topic_idx": topic_idx,
                            "chunk_ids": [chunk_id],
                            "type": "chunk",
                            "label": label,
                            "qna_q": None,
                        }
                    )

    # BM25 over topic text + raw chunk text
    chunk_items = list(chunk_lookup.values())
    chunk_texts = [
        f"{item['text']} {item['section_header']} {' '.join(item['keywords'])} "
        f"{item['master_label']}"
        for item in chunk_items
    ]
    bm25_payload = _bm25_payload(topic_texts, chunk_texts)
    bm25_payload["topic_ids"] = list(range(len(topic_texts)))
    bm25_payload["chunk_ids"] = [item["chunk_id"] for item in chunk_items]

    _save_pickle(index_dir / "chunk_lookup.pkl", chunk_lookup)
    _save_pickle(index_dir / "parent_meta.pkl", parent_meta)
    _save_pickle(index_dir / "sub_meta.pkl", sub_meta)
    _save_pickle(index_dir / "topic_meta.pkl", topic_meta)
    _save_pickle(index_dir / "bm25.pkl", bm25_payload)
    _write_json(index_dir / "chunk_lookup.json", chunk_lookup)
    _write_json(index_dir / "topic_meta.json", topic_meta)

    log.info("Building HNSW over %d nodes", len(hnsw_texts))
    hnsw_status = _build_hnsw(hnsw_texts, hnsw_meta, index_dir)
    if not hnsw_status.get("ok"):
        _save_pickle(index_dir / "hnsw_meta.pkl", hnsw_meta)

    log.info("Building Chroma collections")
    chroma_status = _build_chroma(
        index_dir, chunk_lookup, topic_nodes, topic_texts, hnsw_texts, hnsw_meta
    )

    counts = {
        "chunks": len(chunk_lookup),
        "topics": len(topic_meta),
        "parents": len(parent_meta),
        "sub_categories": len(sub_meta),
        "hnsw_vectors": len(hnsw_texts),
        "topic_nodes": sum(1 for meta in hnsw_meta if meta["type"] == "topic"),
        "qna_nodes": sum(1 for meta in hnsw_meta if meta["type"] == "qna"),
        "description_nodes": sum(1 for meta in hnsw_meta if meta["type"] == "description"),
        "chunk_nodes": sum(1 for meta in hnsw_meta if meta["type"] == "chunk"),
    }
    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "index_dir": str(index_dir),
        "backend": "hnsw+chroma+bm25" if hnsw_status.get("ok") else "bm25+chroma",
        "hnsw": hnsw_status,
        "chroma": chroma_status,
        "counts": counts,
    }
    _write_json(index_dir / "index_meta.json", meta)
    log.info("Index complete: %s", counts)
    return meta
