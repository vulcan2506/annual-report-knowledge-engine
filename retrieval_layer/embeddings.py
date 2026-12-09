"""Embedding wrapper with a deterministic hashing fallback.

The showcase path uses ``sentence-transformers`` with the multilingual
MiniLM model from the reference project. If that package/model is unavailable,
a hashed bag-of-tokens embedding keeps HNSW and Chroma functional instead of
silently disabling the vector path.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Iterable

import numpy as np

from . import config

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


class HashingEmbedder:
    """Deterministic token-hash embedding, used as the no-download fallback."""

    def __init__(self, dimension: int = config.EMBED_DIM):
        self.dimension = dimension
        self.name = f"hashing-{dimension}"

    def encode(
        self,
        texts: Iterable[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        **_: object,
    ) -> np.ndarray:
        rows = []
        for text in texts:
            vector = np.zeros(self.dimension, dtype=np.float32)
            for token in _TOKEN_RE.findall(str(text).lower()):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vector[index] += sign
            norm = float(np.linalg.norm(vector))
            if normalize_embeddings and norm > 0:
                vector /= norm
            rows.append(vector)
        if not rows:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack(rows)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        log.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name, device="cpu")
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        self.name = model_name

    def encode(self, texts: Iterable[str], **kwargs: object) -> np.ndarray:
        kwargs.setdefault("normalize_embeddings", True)
        kwargs.setdefault("show_progress_bar", False)
        return self.model.encode(list(texts), convert_to_numpy=True, **kwargs)


def get_embedder(prefer_model: bool = True):
    if prefer_model:
        try:
            return SentenceTransformerEmbedder(config.EMBED_MODEL)
        except Exception as exc:
            log.warning("SentenceTransformer unavailable (%s); using hashing embedder", exc)
    return HashingEmbedder()
