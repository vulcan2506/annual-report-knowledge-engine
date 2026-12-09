"""Retrieval-layer configuration (mirrors the reference project's config)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Embedding / HNSW
EMBED_MODEL = os.getenv("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
EMBED_DIM = int(os.getenv("EMBED_DIM", "384"))
HNSW_M = int(os.getenv("HNSW_M", "16"))
HNSW_EF_CONSTRUCTION = int(os.getenv("HNSW_EF_CONSTRUCTION", "200"))
HNSW_EF_QUERY = int(os.getenv("HNSW_EF_QUERY", "50"))
HNSW_MAX_ELEMENTS = int(os.getenv("HNSW_MAX_ELEMENTS", "50000"))

# Retrieval
TOP_K_HNSW = int(os.getenv("TOP_K_HNSW", "100"))
TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", "8"))
ROUTE_AMBIGUITY_GAP = float(os.getenv("ROUTE_AMBIGUITY_GAP", "0.13"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.30"))

# Backend selection: "auto" prefers HNSW, then Chroma, then BM25.
RETRIEVAL_BACKEND = os.getenv("RETRIEVAL_BACKEND", "auto").strip().lower()
ENABLE_CHROMA = os.getenv("ENABLE_CHROMA", "1").lower() not in ("0", "false", "no")

# Chroma collection names, same split as the reference project.
CHROMA_COLLECTIONS = {
    "corpus": "corpus",              # raw chunk texts — what things ARE
    "intelligence": "intelligence",  # topic/doc summaries — overviews
    "delta": "delta",                # optional delta findings
    "overlap": "corpus_overlap",     # raw markdown windows
}

# Stage 1 artifact names
CHUNKS_FILE = "chunks.json"
FILTERED_CHUNKS_FILE = "filtered_chunks.json"
TAXONOMY_FILE = "enterprise_nested_topics.json"
REGISTRY_FILE = "topic_registry.csv"
PROFILE_FILE = "profile.json"
INDEX_DIR_NAME = "index"
